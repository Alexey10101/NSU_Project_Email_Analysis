"""Загрузка закреплённых исходников Humanual-Email и SeqXGPT для этапа 4."""
import json
import shutil
from pathlib import Path

from huggingface_hub import hf_hub_download


SOURCES = {
    "snap-stanford/humanual-email": (
        "895c918ef386229106ba8689e78910e71cb9548b",
        ("train", "val", "test"),
    ),
    "TheItCrOw/SeqXGPT": (
        "00ed31354807705f651a3c38b99c2658c0310ea3",
        ("train",),
    ),
}
ROOT = Path(__file__).resolve().parents[2]


def main():
    for repo, (revision, splits) in SOURCES.items():
        target = ROOT / "datasets" / "stage4" / repo.split("/")[-1]
        target.mkdir(parents=True, exist_ok=True)
        for split in splits:
            name = f"{split}-00000-of-00001.parquet"
            cached = hf_hub_download(repo, f"data/{name}", repo_type="dataset", revision=revision)
            temporary = target / (name + ".tmp")
            shutil.copyfile(cached, temporary)
            temporary.replace(target / name)
        (target / "source.json").write_text(
            json.dumps(dict(repo=repo, revision=revision), indent=2) + "\n", encoding="utf-8"
        )


if __name__ == "__main__":
    main()
