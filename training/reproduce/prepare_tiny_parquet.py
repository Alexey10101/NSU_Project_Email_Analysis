from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import random
import sys

from datasets import Image, load_dataset
from huggingface_hub import HfApi, hf_hub_download

sys.path.insert(0, str(Path.cwd() / "scripts"))
import prepare_training_data as preparation

repo, _, _, splits = preparation.SOURCES["tiny_genimage"]
revision = "89c4fe9efd0ebc7ce5c7641ef57d578ccd639c69"
files = HfApi().list_repo_files(repo, repo_type="dataset", revision=revision)
ordered = {}
for split in splits:
    candidates = sorted(file for file in files if file.startswith(f"data/{split}-") and file.endswith(".parquet"))
    random.Random(42).shuffle(candidates)
    if not candidates:
        raise RuntimeError(f"No parquet files for {split}")
    ordered[split] = candidates


def download(filename):
    path = hf_hub_download(repo, filename, repo_type="dataset", revision=revision)
    print(f"Cached {filename}", flush=True)
    return path


with ThreadPoolExecutor(max_workers=2) as pool:
    warm = {split: pool.submit(download, names[0]) for split, names in ordered.items()}
    for result in warm.values():
        result.result()

canonical = Path("datasets/training_sources/tiny_genimage")
if (canonical / "manifest.json").is_file():
    print("Original Tiny-GenImage selection already complete")
    raise SystemExit(0)


def pinned_rows(name, remote, split, active_revision, seed):
    if (name, remote, active_revision) != ("tiny_genimage", repo, revision):
        raise RuntimeError("Unexpected dataset revision")
    for filename in ordered[split]:
        path = download(filename)
        dataset = load_dataset("parquet", data_files=path, split="train", streaming=True)
        dataset = dataset.cast_column("image", Image(decode=False))
        yield from dataset.shuffle(seed=seed, buffer_size=256)


preparation.source_rows = pinned_rows
target = Path("datasets/training_sources_alternate/tiny_genimage")
preparation.prepare("tiny_genimage", target, 1200, seed=42)
manifest = target / "manifest.json"
details = json.loads(manifest.read_text(encoding="utf-8"))
details["source_reader"] = "Official parquet files at the recorded revision, shuffled by seed"
manifest.write_text(json.dumps(details, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
