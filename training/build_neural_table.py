"""
собирает таблицу с нейросетевыми признаками, сохраняя полные пары pasted.
"""

import argparse
import sys
from pathlib import Path

from build_table import build_meta_dataset
from model_utils import print_error
from neural_analyze import DEFAULT_PERTURBATIONS, DEFAULT_SEED

BASE_DIR = Path(__file__).resolve().parents[1]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    colab = Path("/content/datasets/PASTED/data")
    cli.add_argument("--dataset", nargs="+", type=Path, default=[colab if colab.is_dir() else BASE_DIR / "datasets/PASTED/data"])
    cli.add_argument("--output", type=Path, default=BASE_DIR / "training/data/neural_table.csv")
    cli.add_argument("--limit", type=int, help="групп в каждом разбиении; без limit используются все")
    cli.add_argument("--cache", type=Path, default=BASE_DIR / "training/data/fast_cache")
    cli.add_argument("--seed", type=int, default=DEFAULT_SEED)
    cli.add_argument("--no-neural", action="store_true")
    args = cli.parse_args()
    try:
        detector = None
        if not args.no_neural:
            from neural_cache import CachedDetector

            detector = CachedDetector(args.cache)
        build_meta_dataset(args.limit, args.dataset, args.output, detector, DEFAULT_PERTURBATIONS, args.seed)
    except (OSError, KeyError, ValueError, ImportError, RuntimeError) as error:
        print_error(error)
        sys.exit(1)
