"""отбор новых вложений Tiny-GenImage из локального кэша фиксированной версии parquet."""
import argparse
import json
import random
import sys
from pathlib import Path
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / d) for d in ("scripts", "analysis")]
from prepare_training_data import image_record, digest
from model_utils import save_json


def select(cache, extend=False):
    tiny = ROOT / "datasets/training_sources/tiny_genimage"
    revision = json.loads((tiny / "manifest.json").read_text("utf8"))["revision"]
    reserve = ROOT / "datasets/stage4/images"
    dest = reserve.with_name("vision") if extend else reserve
    if (dest / "manifest.json").exists():
        raise FileExistsError("image dataset already prepared")
    dest.mkdir(parents=True, exist_ok=True)
    old = set()
    hashes = set()
    for folder in (tiny, ROOT / "datasets/GenImage/data"):
        for line in (folder / "annotations.jsonl").read_text("utf8").splitlines():
            row = json.loads(line)
            if "dhash" not in row:
                row, _, _ = image_record("tiny_genimage", dict(image=(folder/row["file"]).read_bytes(), label=row["ai_label"]))
            old.add(int(row["dhash"], 16))
            hashes.add(row["sha256"])
    for line in (ROOT / "datasets/stage2/fusion/annotations.jsonl").read_text("utf8").splitlines():
        for key in json.loads(line).get("image_groups", []):
            if key.removeprefix("image:") not in hashes:
                raise ValueError("unaccounted prior attachment")
    if extend:
        for row in json.loads((reserve / "manifest.json").read_text("utf8"))["rows"]:
            old.add(int(row["dhash"],16))
            hashes.add(row["sha256"])
    quota = 410 if extend else 150
    source = cache / "hub/datasets--TheKernel01--Tiny-GenImage/snapshots" / revision / "data/validation-00002-of-00004.parquet"
    if extend:
        source = source.with_name("train-00008-of-00014.parquet")
    table = pq.ParquetFile(source)
    slots = {0: [], 1: []}
    index = -1
    for batch in table.iter_batches(batch_size=64):
        for row in batch.to_pylist():
            index += 1
            if len(slots[row["label"]]) >= quota:
                continue
            data = row["image"]["bytes"]
            if digest(data) in hashes:
                continue
            meta, _, ext = image_record("tiny_genimage", row)
            dhash = int(meta["dhash"], 16)
            if any((previous ^ dhash).bit_count() <= 4 for previous in old):
                continue
            old.add(dhash)
            hashes.add(meta["sha256"])
            name = meta["sha256"] + ext
            (dest / name).write_bytes(data)
            slots[row["label"]].append(dict(meta, file=name, source_index=index))
        if min(map(len, slots.values())) >= quota:
            break
    if min(map(len, slots.values())) < quota:
        raise ValueError("incomplete image reserve")
    for key, rows in slots.items():
        random.Random(420 + key).shuffle(rows)
        for i, row in enumerate(rows):
            row["split"] = "validation" if i < 40 else "test"
    if extend:
        records = []
        for label in (0,1):
            for i, row in enumerate(slots[label]):
                row["split"] = "train" if i < 250 else "validation" if i < 310 else "test"
                records.append(row)
        path = dest / "annotations.jsonl"
        path.write_text("".join(json.dumps(r)+"\n" for r in records),encoding="utf8")
        save_json(dest / "manifest.json",dict(source=source.name,revision=revision,min_dhash_distance=5,
                  annotations_sha256=digest(path.read_bytes()),train=500,validation=120,test=200))
        print("Additional training/validation/test images: 500/120/200")
        return
    save_json(dest / "manifest.json", dict(source=source.name, revision=revision, min_dhash_distance=5,
              validation_per_class=40, test_per_class=110, rows=slots[0]+slots[1]))
    print("New validation/test images per class: 40/110")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--cache", type=Path, required=True)
    cli.add_argument("--extend", action="store_true")
    args = cli.parse_args()
    select(args.cache, args.extend)
