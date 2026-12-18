"""
резервирует часть полных групп писем для обучения итогового catboost.
можно добавить пары вложений из отдельного размеченного набора картинок.
"""

import argparse
import json
import mimetypes
import random
import sys
from collections import defaultdict
from email import policy
from email.parser import BytesParser
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE_DIR / "analysis"))
from model_utils import read_dataset, save_json
from parser import EmailParser


def write_set(output, groups, images=None):
    output.mkdir(parents=True)
    for split in ("train", "validation", "test"):
        for label in ("human", "edited"):
            (output / split / label).mkdir(parents=True)
    with (output / "annotations.jsonl").open("w", encoding="utf-8") as file:
        for index, (group, split, rows) in enumerate(groups, 1):
            values = [(row["path"].read_bytes(), row["target"], row["annotation"]) for row in rows]
            if images:
                original = next(raw for raw, label, _ in values if not label)
                for label in (0, 1):
                    if not images[split, label]:
                        raise ValueError("для каждой группы и класса нужно отдельное изображение")
                    item = images[split, label].pop()
                    raw = item["path"].read_bytes()
                    type_name = mimetypes.guess_type(item["path"].name)[0] or "image/jpeg"
                    msg = BytesParser(policy=policy.default).parsebytes(original)
                    msg.add_attachment(raw, maintype="image", subtype=type_name.split("/")[-1], filename="image" + item["path"].suffix)
                    values.append((msg.as_bytes(policy=policy.SMTP), label,
                                   dict(generation_method="image_only" if label else "original_with_image",
                                        generated_spans=[], image_groups=[item["group"]], image_ai_label=label)))
            for variant, (raw, label, annotation) in enumerate(values, 1):
                category = "edited" if label else "human"
                relative = f"{split}/{category}/sample_{index:06d}_v{variant}.eml"
                (output / relative).write_bytes(raw)
                annotation = dict(annotation, file=relative, split=split, group_id=group, ai_label=label)
                file.write(json.dumps(annotation, ensure_ascii=False) + "\n")
    save_json(output / "manifest.json", dict(groups=len(groups), independent_fusion=images is not None,
                                             note="группы зарезервированы до обучения базовых моделей"))


def prepare(datasets, output, reserve=.3, images=None, seed=42):
    groups = defaultdict(list)
    for directory in datasets:
        for row in read_dataset(directory):
            groups[row["group_id"]].append(row)
    if any(len({row["split"] for row in rows}) != 1 for rows in groups.values()):
        raise ValueError("группа пересекает разбиения")
    names = sorted(groups)
    random.Random(seed).shuffle(names)
    count = max(20, round(len(names) * reserve))
    if len(names) - count < 20:
        raise ValueError("нужны хотя бы 40 групп для независимого набора")
    selected = names[:count]
    fusion = [(group, "train" if index < int(count * .7) else "validation" if index < int(count * .85) else "test", groups[group])
              for index, group in enumerate(selected)]
    base = [(group, groups[group][0]["split"], groups[group]) for group in names[count:]]
    if {row[1] for row in base} != {"train", "validation", "test"}:
        raise ValueError("после отбора в базовом наборе нет всех трёх частей")
    image_rows = None
    if images:
        image_rows = defaultdict(list)
        root = Path(images).resolve()
        seen = set()
        for line in (root / "annotations.jsonl").read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            group = row.get("group", row.get("group_id", row.get("sha256")))
            if not group or group in seen:
                continue
            path = (root / row["file"]).resolve()
            if not path.is_relative_to(root) or not path.is_file():
                raise ValueError("неверный файл изображения")
            seen.add(group)
            image_rows[row["split"], row["ai_label"]].append(dict(path=path, group=group))
        for split in ("train", "validation", "test"):
            needed = sum(row[1] == split for row in fusion)
            for label in (0, 1):
                if len(image_rows[split, label]) < needed:
                    raise ValueError(f"для {split} не хватает отдельных изображений класса {label}")
                random.Random(seed).shuffle(image_rows[split, label])
    if output.exists():
        raise ValueError("выходная папка уже существует")
    write_set(output / "base", base)
    parser = EmailParser()
    base_html = [item for item in base if all(parser.parse_from_file(row["path"]).text_html for row in item[2])]
    base_text = [item for item in base if item not in base_html]
    for label, values in (("base_html", base_html), ("base_text", base_text)):
        if len(values) >= 20 and {row[1] for row in values} == {"train", "validation", "test"}:
            write_set(output / label, values)
    write_set(output / "fusion", fusion, image_rows)
    save_json(output / "reserved_groups.json", selected)
    return dict(base=len(base), fusion=len(fusion))


def reserve_images(source, output, limit=100, seed=42):
    import shutil
    source = Path(source).resolve()
    if output.exists():
        raise ValueError("выходная папка уже существует")
    rows = [json.loads(line) for line in (source / "annotations.jsonl").read_text(encoding="utf-8").splitlines()]
    groups = defaultdict(list)
    for row in rows:
        group = row.get("group", row.get("group_id", row.get("sha256")))
        if not group:
            raise ValueError("у изображения нет группы")
        groups[group].append(row)
    reserved = set()
    for split in ("train", "validation", "test"):
        for label in (0, 1):
            candidates = [name for name, items in groups.items() if name not in reserved and
                          all(row["split"] == split for row in items) and any(row["ai_label"] == label for row in items)]
            random.Random(seed).shuffle(candidates)
            if len(candidates) < limit + 2:
                raise ValueError(f"для {split} класса {label} не хватает изображений")
            reserved.update(candidates[:limit])
    for category in ("base", "fusion"):
        target = output / category
        target.mkdir(parents=True)
        with (target / "annotations.jsonl").open("w", encoding="utf-8") as file:
            for group, items in groups.items():
                if (group in reserved) != (category == "fusion"):
                    continue
                for row in items:
                    path = (source / row["file"]).resolve()
                    if not path.is_relative_to(source) or not path.is_file():
                        raise ValueError("неверный путь изображения")
                    relative = Path(row["file"])
                    destination = target / relative
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    try:
                        destination.hardlink_to(path)
                    except OSError:
                        shutil.copyfile(path, destination)
                    file.write(json.dumps(row, ensure_ascii=False) + "\n")
        import hashlib
        save_json(target / "manifest.json", dict(source=source.name, reserved=category == "fusion",
                  annotations_sha256=hashlib.sha256((target / "annotations.jsonl").read_bytes()).hexdigest()))
    return len(reserved)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--dataset", nargs="+", type=Path)
    cli.add_argument("--output", required=True, type=Path)
    cli.add_argument("--reserve", type=float, default=.3)
    cli.add_argument("--images", type=Path, help="отдельный набор, исключённый из обучения детекторов изображений")
    cli.add_argument("--reserve-images", type=Path, help="сначала отделить картинки для итогового набора")
    cli.add_argument("--images-per-class", type=int, default=100)
    args = cli.parse_args()
    if not 0 < args.reserve < 1:
        cli.error("доля должна быть от 0 до 1")
    if args.reserve_images:
        if args.images_per_class < 1:
            cli.error("число изображений должно быть положительным")
        print(reserve_images(args.reserve_images, args.output, args.images_per_class))
    elif args.dataset:
        print(prepare(args.dataset, args.output, args.reserve, args.images))
    else:
        cli.error("укажи --dataset или --reserve-images")
