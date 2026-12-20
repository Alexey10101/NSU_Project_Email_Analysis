from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import random
import sys

from huggingface_hub import hf_hub_download

sys.path.insert(0, str(Path.cwd() / "scripts"))
import prepare_training_data as preparation

name = "llmtrace_spans"
repo = "iitolstykh/LLMTrace_detection"
revision = "332053804f8798177ff2ecb1148e1839ed429ba3"
files = {"train": "train.jsonl", "validation": "valid.jsonl", "test": "test.jsonl"}
excluded = Counter()
original_text_records = preparation.text_records


def download(filename):
    path = hf_hub_download(repo, filename, repo_type="dataset", revision=revision)
    print(f"Cached LLMTrace Detection {filename}", flush=True)
    return path


with ThreadPoolExecutor(max_workers=3) as pool:
    jobs = {split: pool.submit(download, filename) for split, filename in files.items()}
    downloads = {split: job.result() for split, job in jobs.items()}


def shuffled_rows(source, remote, split, active_revision, seed):
    if (source, remote, active_revision) != (name, repo, revision):
        raise RuntimeError("Unexpected LLMTrace Detection revision")
    with Path(downloads[split]).open("rb") as stream:
        index = [0]
        while line := stream.readline():
            index.append(stream.tell())
        index.pop()
        print(f"LLMTrace Detection/{split}: {len(index)} source rows", flush=True)
        random.Random(f"{seed}:{split}").shuffle(index)
        for position in index:
            stream.seek(position)
            yield json.loads(stream.readline())


def checked_text_records(source, row):
    spans = row.get("ai_char_intervals")
    source_label = str(row.get("label", "")).lower()
    if source_label in ("ai", "mixed") and not spans:
        excluded["positive_without_spans"] += 1
        return
    if source_label == "human" and spans:
        excluded["human_with_ai_spans"] += 1
        return
    try:
        yield from original_text_records(source, row)
    except ValueError as error:
        if str(error) != "неверные символьные границы":
            raise
        excluded["invalid_character_offsets"] += 1


preparation.text_records = checked_text_records
preparation.source_rows = shuffled_rows
dataset_root = Path("datasets").resolve()
canonical = dataset_root / "training_sources" / name
staging = dataset_root / "training_sources_filtered_native"
target = staging / name
if (canonical / "manifest.json").is_file():
    raise SystemExit("Canonical selection already exists")
preparation.prepare(name, target, 1200, seed=42)
manifest = target / "manifest.json"
details = json.loads(manifest.read_text(encoding="utf-8"))
details["source_reader"] = "Official JSONL files at the recorded revision, seeded shuffled row offsets"
details["excluded_source_annotations"] = dict(excluded)
manifest.write_text(json.dumps(details, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
if not details["quota_filled"]:
    raise ValueError(f"Unfilled sample quotas: {details['counts']}")
backup = staging / "stream-incomplete"
for folder in (canonical, target, backup):
    if not folder.resolve().is_relative_to(dataset_root):
        raise ValueError(f"Unexpected dataset path: {folder}")
if canonical.exists():
    canonical.rename(backup)
try:
    target.rename(canonical)
except OSError:
    if backup.exists() and not canonical.exists():
        backup.rename(canonical)
    raise
print(f"LLMTrace Detection ready; excluded source annotations: {dict(excluded)}", flush=True)
