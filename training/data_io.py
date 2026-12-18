"""общая разметка текстов, изображений и писем для обучения нейросетей."""

import hashlib
import json
import re
from pathlib import Path

from model_utils import SimilarImages, read_dataset
from parser import EmailParser


SPLITS = ("train", "validation", "test")


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def text_key(text):
    return sha256(re.sub(r"\s+", " ", text).strip().casefold().encode("utf-8"))


def json_rows(directory):
    directory = Path(directory)
    annotations = directory / "annotations.jsonl"
    manifest = directory / "manifest.json"
    if not manifest.is_file():
        raise ValueError(f"нет завершённого датасета: {directory}")
    meta = json.loads(manifest.read_text(encoding="utf-8"))
    if meta.get("annotations_sha256") and sha256(annotations.read_bytes()) != meta["annotations_sha256"]:
        raise ValueError(f"неверная контрольная сумма разметки: {directory}")
    with annotations.open(encoding="utf-8") as file:
        for line in file:
            if line.strip():
                yield json.loads(line)


def mail_rows(directory):
    parser = EmailParser()
    for row in read_dataset(directory):
        message = parser.parse_from_file(row["path"])
        text = message.text_plain or message.extracted_text_from_html
        if not text:
            continue
        annotation = row["annotation"]
        spans = None
        if not row["target"]:
            spans = []
        elif message.text_plain and annotation.get("generated_spans") is not None:
            spans = [[part["start"], part["end"]] for part in annotation["generated_spans"] if part.get("zone") == "body"]
            if not spans:
                spans = None
        if row["target"] and spans is None and ("html" in annotation.get("generation_method", "") or
                                                annotation.get("generation_method") == "image_only"):
            continue
        yield dict(id=text_key(text), text=text, label=row["target"], split=row["split"], group=row["group_id"],
                   source=Path(directory).name, language=annotation.get("language", "unknown"), spans=spans,
                   domain="email", weight=row["weight"])


def load_records(datasets=(), email_dirs=(), task="text"):
    if task == "image" and email_dirs:
        raise ValueError("для изображений нужна отдельная разметка")
    all_rows = []
    for path in datasets:
        root = Path(path).resolve()
        for row in json_rows(root):
            label = row.get("label", row.get("ai_label"))
            group = row.get("group", row.get("group_id"))
            if label not in (0, 1) or not group or row.get("split") not in SPLITS:
                raise ValueError(f"неверная разметка: {path}")
            value = dict(row, label=label, group=group, source=row.get("source", root.name), weight=float(row.get("weight", 1)))
            if task == "image":
                filename = (root / row["file"]).resolve()
                if not filename.is_relative_to(root) or not filename.is_file():
                    raise ValueError("изображение отсутствует или находится вне датасета")
                value.update(path=str(filename), id=row.get("sha256") or sha256(filename.read_bytes()))
            elif isinstance(row.get("text"), str) and row["text"].strip():
                value.update(id=text_key(row["text"]))
            else:
                continue
            all_rows.append(value)
    if task != "image":
        for path in email_dirs:
            all_rows.extend(mail_rows(path))

    parts = {split: [] for split in SPLITS}
    group_splits, duplicates = {}, {}
    similar = SimilarImages()
    # при пересечении источников сначала оставляем тест и validation, чтобы не допустить утечки в train.
    for row in sorted(all_rows, key=lambda item: -SPLITS.index(item["split"])):
        key, split, group = row["id"], row["split"], row["group"]
        if key in duplicates:
            if duplicates[key]["label"] != row["label"]:
                raise ValueError("одинаковые данные имеют разные метки")
            continue
        if group in group_splits and group_splits[group] != split:
            continue
        spans = row.get("spans")
        if task == "spans" and spans is None:
            continue
        if task != "image" and spans is not None and any(
                len(pair) != 2 or not 0 <= pair[0] < pair[1] <= len(row["text"]) for pair in spans):
            raise ValueError("символьная разметка выходит за границы текста")
        if task == "image" and row.get("dhash") and not similar.add(int(row["dhash"], 16)):
            continue
        duplicates[key] = row
        group_splits[group] = split
        parts[split].append(row)
    if any({row["label"] for row in rows} != {0, 1} for rows in parts.values()):
        raise ValueError("в train, validation и test нужны оба класса")
    return parts


def data_identity(parts, task):
    values = {split: [(row["id"], row["group"], row["label"], row.get("spans") if task == "spans" else None)
                      for row in rows] for split, rows in parts.items()}
    return sha256(json.dumps(values, ensure_ascii=False, sort_keys=True).encode("utf-8"))
