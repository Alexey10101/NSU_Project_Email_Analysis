"""
подготавливает небольшие или полные выборки hugging face по выбранным источникам.
сохраняет разметку авторства, группы, исходные разбиения и ревизию датасета.
без аргумента --source выводит план загрузки; большие наборы читаются потоком.
"""

import argparse
import csv
import hashlib
import io
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE_DIR / "analysis"))
from model_utils import SimilarImages, save_json


ROOT = BASE_DIR / "datasets" / "training_sources"
SOURCES = {
    "llmtrace": ("iitolstykh/LLMTrace_classification", 20000, "text", ("train", "validation", "test")),
    "llmtrace_spans": ("iitolstykh/LLMTrace_detection", 5000, "text", ("train", "validation", "test")),
    "seqxgpt": ("TheItCrOw/SeqXGPT", 5000, "text", ("train",)),
    "roft": ("liamdugan/roft", 5000, "text", ("train",)),
    "tiny_genimage": ("TheKernel01/Tiny-GenImage", 10000, "image", ("train", "validation")),
    "defactify": ("Rajarshi-Roy-research/Defactify_Image_Dataset", 10000, "image", ("train", "validation", "test")),
    "ntire": ("deepfakesMSU/NTIRE-RobustAIGenDetection-train", 10000, "image", ("train",)),
}
STARTER = ("llmtrace", "llmtrace_spans", "tiny_genimage")


def digest(value):
    return hashlib.sha256(value.encode("utf-8") if isinstance(value, str) else value).hexdigest()


def normalized(text):
    return re.sub(r"\s+", " ", text).strip().casefold()


def split_group(group, seed=42):
    value = int(digest(f"{seed}:{group}")[:8], 16) / 2**32
    return "train" if value < 0.7 else "validation" if value < 0.85 else "test"


def assigned_split(group, original, available, seed):
    if available == ("train",):
        return split_group(group, seed)
    if original == "validation" and "test" not in available:
        return "validation" if int(digest(f"{seed}:{group}")[-1], 16) < 8 else "test"
    return original


def text_records(name, row):
    if name == "roft":
        prompt = str(row.get("prompt_body") or "").replace("_SEP_", " ").strip()
        body = str(row.get("gen_body") or "").replace("_SEP_", " ").strip()
        group = "roft:" + str(row.get("prompt"))
        if prompt:
            yield dict(text=prompt, label=0, language="en", group=group, spans=[], domain=row.get("dataset"))
        # в roft одна генерация может иметь несколько человеческих аннотаций, метки аннотатора не используем
        if body and row.get("model") and str(row["model"]).casefold() not in ("human", "original", "real"):
            yield dict(text=body, label=1, language="en", group=group, spans=[[0, len(body)]],
                       domain=row.get("dataset"), generator=row["model"], boundary_index=row.get("true_boundary_index"))
        return
    text = row.get("text")
    label = str(row.get("label", "")).lower()
    if not isinstance(text, str) or not text.strip() or label not in ("human", "ai", "mixed"):
        return
    if name.startswith("llmtrace"):
        group = "llmtrace:" + str(row["topic_id"])
    else:
        group = name + ":" + digest(normalized(text))
    language = "ru" if row.get("lang") == "ru" else "en"
    spans = row.get("ai_char_intervals")
    if spans is not None:
        if any(len(pair) != 2 or not 0 <= pair[0] < pair[1] <= len(text) for pair in spans):
            raise ValueError("неверные символьные границы")
    elif label == "human":
        spans = []
    yield dict(text=text, label=int(label != "human"), language=language, group=group, spans=spans,
               original_label=label, generator=row.get("model", row.get("agent")), domain=row.get("data_type", row.get("domain")))


def image_record(name, row):
    from PIL import Image, ImageOps
    image = row["Image"] if name == "defactify" else row["image"]
    if isinstance(image, dict):
        if image.get("bytes") is not None:
            raw = image["bytes"]
        elif image.get("path"):
            raw = Path(image["path"]).read_bytes()
        else:
            raise ValueError("изображение без данных")
    elif isinstance(image, (bytes, bytearray)):
        raw = bytes(image)
    else:
        with io.BytesIO() as stream:
            image.save(stream, format="PNG")
            raw = stream.getvalue()
    label = int(row["Label_A"] if name == "defactify" else row["label"])
    if label not in (0, 1):
        raise ValueError("нет бинарной метки изображения")
    with Image.open(io.BytesIO(raw)) as picture:
        if picture.width * picture.height > 25_000_000:
            raise ValueError("слишком большое изображение")
        small = ImageOps.exif_transpose(picture).convert("L").resize((9, 8))
        values = list(small.getdata())
        fingerprint = sum((values[i] > values[i - 1]) << (i - i//9 - 1)
                          for i in range(72) if i % 9)
        format_name = picture.format.lower()
    group = ("caption:" + digest(normalized(str(row["Caption"])))) if name == "defactify" else "image:" + digest(raw)
    return dict(label=label, group=group, generator=row.get("Label_B", row.get("generator")),
                dhash=f"{fingerprint:016x}", sha256=digest(raw)), raw, {"jpeg": ".jpg", "png": ".png", "webp": ".webp"}.get(format_name, ".img")


def ntire_rows(repo, revision, seed, limit):
    from huggingface_hub import hf_hub_download
    shards = list(range(6))
    random.Random(seed).shuffle(shards)
    for shard in shards:
        folder = f"shard_{shard}"
        labels = hf_hub_download(repo, f"{folder}/labels.csv", repo_type="dataset", revision=revision)
        with open(labels, encoding="utf-8-sig", newline="") as file:
            rows = list(csv.DictReader(file))
        random.Random(seed + shard).shuffle(rows)
        for row in rows:
            name = row["image_name"]
            if not Path(name).suffix:
                name += ".jpg"
            if Path(name).name != name:
                raise ValueError("неверное имя изображения")
            yield dict(image_path=f"{folder}/images/{name}", label=int(row["label"]))


def source_rows(name, repo, original, revision, seed):
    if name == "ntire":
        return ntire_rows(repo, revision, seed, None)
    from datasets import load_dataset, Image
    data = load_dataset(repo, split=original, revision=revision, streaming=True)
    if SOURCES[name][2] == "image":
        data = data.cast_column("Image" if name == "defactify" else "image", Image(decode=False))
    return data.shuffle(seed=seed, buffer_size=256 if SOURCES[name][2] == "image" else 4000)


def prepare(name, output, limit, seed=42):
    from huggingface_hub import HfApi, hf_hub_download
    repo, _, kind, available = SOURCES[name]
    revision = HfApi().dataset_info(repo).sha
    output = Path(output)
    if output.exists():
        if (output / "manifest.json").is_file():
            raise ValueError(f"выборка уже существует: {output}")
        raise ValueError(f"неполный каталог: выбери новый путь --output-dir ({output})")
    output.mkdir(parents=True)
    counts, groups, seen = Counter(), {}, set()
    images = SimilarImages()
    quota = {"train": int(limit * .7), "validation": int(limit * .15), "test": limit - int(limit * .7) - int(limit * .15)} if limit else {}
    categories = [(lang, label) for lang in ("ru", "en") for label in (0, 1)] if name.startswith("llmtrace") else [(None, label) for label in (0, 1)]
    quotas = {(split, *category): maximum // len(categories) for split, maximum in quota.items() for category in categories}
    def filled():
        return bool(quotas) and all(counts[key] >= value for key, value in quotas.items())

    with (output / "annotations.jsonl").open("w", encoding="utf-8") as file:
        for original in reversed(available):
            if filled():
                break
            for row in source_rows(name, repo, original, revision, seed):
                records = []
                if kind == "text":
                    records = [(record, None, None) for record in text_records(name, row)]
                else:
                    if name == "ntire":
                        path = hf_hub_download(repo, row["image_path"], repo_type="dataset", revision=revision)
                        row["image"] = dict(path=path)
                    try:
                        records = [image_record(name, row)]
                    except (OSError, ValueError):
                        continue
                for record, raw, extension in records:
                    key = record.get("sha256") or digest(normalized(record["text"]))
                    split = assigned_split(record["group"], original, available, seed)
                    category = split, record.get("language") if name.startswith("llmtrace") else None, record["label"]
                    if key in seen or (record["group"] in groups and groups[record["group"]] != split):
                        continue
                    if quotas and counts[category] >= quotas[category]:
                        continue
                    if raw and not images.add(int(record["dhash"], 16)):
                        continue
                    if raw:
                        relative = f"{split}/{key}{extension}"
                        (output / split).mkdir(exist_ok=True)
                        (output / relative).write_bytes(raw)
                        record["file"] = relative
                    record.update(id=key, split=split, source=name, ai_label=record["label"], group_id=record["group"])
                    file.write(json.dumps(record, ensure_ascii=False) + "\n")
                    seen.add(key)
                    groups[record["group"]] = split
                    counts[category] += 1
                    if len(seen) % 500 == 0:
                        print(f"{name}: {len(seen)}", flush=True)
                if filled():
                    break
                target_splits = ("validation", "test") if original == "validation" and "test" not in available else (original,)
                if quota and available != ("train",) and all(counts[key] >= maximum for key, maximum in quotas.items()
                                                               if key[0] in target_splits):
                    break
    summary = {split: {str(label): sum(counts[key] for key in counts if key[0] == split and key[2] == label)
                       for label in (0, 1)} for split in ("train", "validation", "test")}
    if any(not all(part.values()) for part in summary.values()):
        raise ValueError(f"не во всех разбиениях есть оба класса: {summary}")
    save_json(output / "manifest.json", dict(repo=repo, revision=revision, type=kind, seed=seed,
              limit=limit, counts=summary, groups=len(groups), annotations_sha256=digest((output / "annotations.jsonl").read_bytes()),
              source_licenses="проверь условия источника перед распространением", quota_filled=filled() if quota else None))
    print(name, summary, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", nargs="+", choices=[*SOURCES, "starter", "all"])
    cli.add_argument("--output-dir", type=Path, default=ROOT)
    cli.add_argument("--limit", type=int)
    cli.add_argument("--full", action="store_true")
    cli.add_argument("--seed", type=int, default=42)
    args = cli.parse_args()
    if not args.source:
        print(json.dumps({key: dict(repo=row[0], starter_limit=row[1], type=row[2]) for key, row in SOURCES.items()}, indent=2))
    else:
        if args.full and args.limit is not None or args.limit is not None and args.limit < 40:
            cli.error("укажи --limit не меньше 40 или --full")
        selected = tuple(dict.fromkeys(value for item in args.source for value in
                         (STARTER if item == "starter" else tuple(SOURCES) if item == "all" else (item,))))
        for name in selected:
            prepare(name, args.output_dir / name, None if args.full else args.limit or SOURCES[name][1], args.seed)
