from collections import Counter, defaultdict
from email import policy
from email.parser import BytesParser
from pathlib import Path
import hashlib
import json
import mimetypes
import random
import sys

repo, dest, image_reserve, reports = map(Path, sys.argv[1:])
sys.path[:0] = [str(repo / folder) for folder in ("analysis", "scripts")]
from model_utils import read_dataset, save_json
from prepare_fusion_data import write_set

splits = ("train", "validation", "test")
seed = 42


def grouped(location, language=None):
    results = defaultdict(list)
    for row in read_dataset(location):
        if language:
            row["annotation"] = dict(row["annotation"], language=language)
        results[row["group_id"]].append(row)
    return {group: (group, rows[0]["split"], rows) for group, rows in results.items()}


def shuffled(records, split, source):
    candidates = sorted((entry for entry in records.values() if entry[1] == split), key=lambda entry: entry[0])
    random.Random(f"{seed}:{source}:{split}").shuffle(candidates)
    return candidates


def divide(source, records, fraction):
    base, reserved = [], []
    for split in splits:
        candidates = shuffled(records, split, source)
        selected = round(len(candidates) * fraction)
        reserved.extend(candidates[:selected])
        base.extend(candidates[selected:])
    return base, reserved


def materialize(name, entries):
    target = dest / name
    if not (target / "manifest.json").is_file():
        write_set(target, entries)
    return target


def ids(entries):
    return {entry[0] for entry in entries}


def checks(partitions):
    seen = {}
    seen_raw = {}
    for name, entries in partitions.items():
        for group, split, rows in entries:
            if name == "fusion" and group in seen:
                raise ValueError(f"group belongs to {seen[group]} and fusion")
            if group in seen and seen[group] != name:
                raise ValueError("group assigned to independent source components")
            seen[group] = name
            for row in rows:
                for raw_id in (hashlib.sha256(row["path"].read_bytes()).hexdigest(), row["annotation"].get("source_sha256")):
                    if not raw_id:
                        continue
                    previous = seen_raw.setdefault(raw_id, (name, split))
                    if previous != (name, split):
                        raise ValueError(f"source hash crosses {previous} and {(name, split)}")


def add_images(target, entries):
    manifest = json.loads((target / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("images_added"):
        return manifest["attached"]
    pool = defaultdict(list)
    for line in (image_reserve / "annotations.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        pool[row["split"], row["ai_label"]].append(row)
    assignments = defaultdict(dict)
    for split in splits:
        available = min(len(pool[split, 0]), len(pool[split, 1]))
        indices = [i for i, entry in enumerate(entries, 1) if entry[1] == split]
        random.Random(f"{seed}:attachments:{split}").shuffle(indices)
        for label in (0, 1):
            random.Random(f"{seed}:attachments:{split}:{label}").shuffle(pool[split, label])
        assignments[split] = {i: (pool[split, 0][j], pool[split, 1][j]) for j, i in enumerate(indices[:available])}
    annotations = target / "annotations.jsonl"
    original_rows = [json.loads(line) for line in annotations.read_text(encoding="utf-8").splitlines()]
    original_rows = [row for row in original_rows if not row.get("image_groups")]
    added = []
    for i, (group, split, rows) in enumerate(entries, 1):
        if i not in assignments[split]:
            continue
        human = next(row for row in rows if row["target"] == 0)
        raw_mail = human["path"].read_bytes()
        for attachment in assignments[split][i]:
            label = attachment["ai_label"]
            original = (image_reserve / attachment["file"]).resolve()
            if not original.is_relative_to(image_reserve.resolve()):
                raise ValueError("attachment is outside the reserve")
            image = original.read_bytes()
            if hashlib.sha256(image).hexdigest() != attachment["sha256"]:
                raise ValueError("attachment hash mismatch")
            message = BytesParser(policy=policy.default).parsebytes(raw_mail)
            mime = mimetypes.guess_type(original.name)[0] or "image/jpeg"
            message.add_attachment(image, maintype="image", subtype=mime.split("/")[-1], filename="image" + original.suffix)
            category = "edited" if label else "human"
            relative = f"{split}/{category}/sample_{i:06d}_image.eml"
            (target / relative).write_bytes(message.as_bytes(policy=policy.SMTP))
            added.append(dict(human["annotation"], file=relative, split=split, group_id=group, ai_label=label,
                              generation_method="image_only" if label else "original_with_image", generated_spans=[],
                              image_groups=[attachment["group"]], image_ai_label=label))
    assert len({row["image_groups"][0] for row in added}) == len(added)
    temp = annotations.with_suffix(".tmp")
    temp.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in original_rows + added), encoding="utf-8")
    temp.replace(annotations)
    counts = dict(Counter(row["split"] for row in added))
    save_json(target / "manifest.json", dict(manifest, images_added=True, attached=counts,
                                             annotations_sha256=hashlib.sha256(annotations.read_bytes()).hexdigest()))
    return counts


full_pasted = grouped(repo / "datasets" / "PASTED" / "data", "en")
pasted_caps = {"train": 750, "validation": 180, "test": 838}
pasted = [entry for split in splits for entry in shuffled(full_pasted, split, "PASTED")[:pasted_caps[split]]]
mail, fusion_mail = divide("Multilingual", grouped(repo / "datasets" / "Multilingual" / "data"), .35)
html, fusion_html = divide("HTML_AI", grouped(repo / "datasets" / "HTML_AI" / "data_v2"), .35)
fusion = fusion_mail + fusion_html
parts = dict(pasted=pasted, multilingual=mail, html_legacy=html, fusion=fusion)
checks(parts)
paths = {name: materialize(name, entries) for name, entries in parts.items()}
attached = add_images(paths["fusion"], fusion)
data = dict(seed=seed, pasted_caps=pasted_caps, raw_hash_disjoint=True, case_1_used=False,
            subsets={name: {split: sum(row[1] == split for row in entries) for split in splits} for name, entries in parts.items()},
            fusion_attached_images=attached,
            annotation_sha256={name: hashlib.sha256((p / "annotations.jsonl").read_bytes()).hexdigest() for name, p in paths.items()})
for path in paths.values():
    read_dataset(path)
save_json(dest / "split_manifest.json", data)
save_json(reports / "split_manifest.json", data)
print(json.dumps(data, ensure_ascii=False, indent=2))
