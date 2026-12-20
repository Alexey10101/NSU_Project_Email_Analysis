from concurrent.futures import ThreadPoolExecutor
from itertools import islice
from pathlib import Path
import json
import random
import sys
import time

import subprocess
from urllib.parse import urlencode

sys.path.insert(0, str(Path.cwd() / "scripts"))
import prepare_training_data as preparation

expected = {
    "llmtrace": "252e21e3dca713bc82bc3c1ef73bf533d7c9fc7e",
    "llmtrace_spans": "332053804f8798177ff2ecb1148e1839ed429ba3",
}


def get_rows(repo, split, offset, length):
    params = dict(dataset=repo, config="default", split=split, offset=offset, length=length)
    for attempt in range(3):
        try:
            url = "https://datasets-server.huggingface.co/rows?" + urlencode(params)
            response = subprocess.run(
                ["curl.exe", "--fail", "--silent", "--show-error", "--max-time", "22", url],
                capture_output=True, check=True, timeout=27,
            )
            return json.loads(response.stdout)
        except (subprocess.SubprocessError, ValueError):
            if attempt == 2:
                raise
            time.sleep(2**attempt)


def indexed_rows(name, repo, split, revision, seed):
    if revision != expected[name]:
        raise RuntimeError(f"Unexpected revision for {name}: {revision}")
    first = get_rows(repo, split, 0, 1)
    total = first["num_rows_total"]
    offsets = list(range(0, total, 100))
    rng = random.Random(f"{seed}:{name}:{split}")
    rng.shuffle(offsets)
    print(f"{name}/{split}: {total} source rows", flush=True)
    offsets = iter(offsets)
    with ThreadPoolExecutor(max_workers=3) as pool:
        while batch := list(islice(offsets, 3)):
            workers = [pool.submit(get_rows, repo, split, offset, min(100, total - offset)) for offset in batch]
            rows = []
            for worker in workers:
                response = worker.result()
                rows.extend(item["row"] for item in response["rows"] if not item.get("truncated_cells"))
            rng.shuffle(rows)
            yield from rows


def prepare_source(name):
    canonical = Path("datasets/training_sources") / name
    if (canonical / "manifest.json").is_file():
        print(f"{name}: original selection already completed", flush=True)
        return
    target = Path("datasets/training_sources_alternate") / name
    preparation.prepare(name, target, 1200, seed=42)
    manifest = target / "manifest.json"
    details = json.loads(manifest.read_text(encoding="utf-8"))
    details["source_reader"] = "Official Hugging Face Dataset Viewer /rows, seeded shuffled offsets"
    manifest.write_text(json.dumps(details, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"{name} indexed selection ready", flush=True)


preparation.source_rows = indexed_rows
with ThreadPoolExecutor(max_workers=2) as pool:
    jobs = [pool.submit(prepare_source, name) for name in expected]
    for job in jobs:
        job.result()
