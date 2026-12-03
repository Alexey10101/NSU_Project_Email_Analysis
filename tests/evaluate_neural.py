"""
проверяет нейросетевой анализ на парных письмах pasted.
калибровка и порог подбираются на validation, итоговые метрики считаются на test.
"""

import argparse
import random
import sys
from collections import defaultdict
from pathlib import Path
from time import perf_counter

BASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE_DIR / "analysis"))

from model_utils import calculate_metrics, calibrate, print_error, print_json, read_dataset
from neural_analyze import DEFAULT_EVAL_MODEL, DEFAULT_PERTURBATIONS, DEFAULT_REF_MODEL, DEFAULT_SEED, get_detector
from parser import EmailParser, clean_email_body
from text_analyze import sigmoid


def plot_report(labels, probabilities, threshold, path):
    import matplotlib.pyplot as plt
    from sklearn.metrics import RocCurveDisplay

    figure, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for label, title in ((0, "оригиналы"), (1, "ИИ-версии")):
        axes[0].hist([p for p, y in zip(probabilities, labels) if y == label],
                     bins=16, range=(0, 1), alpha=0.6, label=title)
    axes[0].axvline(threshold, color="black", linestyle="--", label="порог")
    axes[0].set(xlabel="калиброванная оценка", ylabel="писем")
    axes[0].legend()
    RocCurveDisplay.from_predictions(labels, probabilities, ax=axes[1])
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150)
    plt.close(figure)


def evaluate_dataset(dataset, detector, limit=50, seed=DEFAULT_SEED, max_fpr=0.2):
    if limit < 1 or not 0 <= max_fpr <= 1:
        raise ValueError("нужны положительный limit и max-fpr от 0 до 1")
    records = read_dataset(dataset)
    report = dict(mask_model=detector.mask_name, eval_model=detector.eval_name,
                  perturbations=DEFAULT_PERTURBATIONS, seed=seed, coverage={})
    parser = EmailParser()
    chart = None

    for split in ("validation", "test"):
        groups = defaultdict(list)
        for row in records:
            if row["split"] == split:
                groups[row["group_id"]].append(row)
        names = sorted(groups)
        random.Random(seed).shuffle(names)
        selected = names[:limit]
        observations = []
        seconds = 0.0
        for name in selected:
            group = []
            for row in groups[name]:
                parsed = parser.parse_from_file(row["path"])
                text = clean_email_body(parsed.text_plain or parsed.extracted_text_from_html)
                start = perf_counter()
                value = detector.evaluate(text, DEFAULT_PERTURBATIONS, seed)["neural_discrepancy"]
                seconds += perf_counter() - start
                group.append((row["target"], row["weight"], value))
            if all(value is not None for _, _, value in group):
                observations.extend(group)

        if {label for label, _, _ in observations} != {0, 1}:
            raise ValueError(f"в {split} нужны оцениваемые пары для обоих классов")
        labels = [label for label, _, _ in observations]
        weights = [weight for _, weight, _ in observations]
        scores = [value for _, _, value in observations]
        report["coverage"][split] = dict(groups_selected=len(selected), emails_scored=len(scores),
                                         emails_selected=sum(len(groups[name]) for name in selected),
                                         inference_seconds=round(seconds, 3))
        if split == "validation":
            report["calibration"] = calibrate(scores, labels, weights, max_fpr)
            continue
        cal = report["calibration"]
        probabilities = [sigmoid(cal["weight"] * score + cal["bias"]) for score in scores]
        report["test"] = calculate_metrics(probabilities, labels, weights, cal["threshold"])
        report["test_raw_roc_auc"] = calculate_metrics([sigmoid(x) for x in scores], labels, weights)["roc_auc"]
        chart = (labels, probabilities, cal["threshold"])
    return report, chart


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    colab = Path("/content/datasets/PASTED/data")
    cli.add_argument("--dataset", type=Path, default=colab if colab.is_dir() else BASE_DIR / "datasets/PASTED/data")
    cli.add_argument("--output", type=Path)
    cli.add_argument("--plot", type=Path)
    cli.add_argument("--limit", type=int, default=50, help="групп в каждом разбиении")
    cli.add_argument("--seed", type=int, default=DEFAULT_SEED)
    cli.add_argument("--max-fpr", type=float, default=0.2)
    cli.add_argument("--ref-model", default=DEFAULT_REF_MODEL)
    cli.add_argument("--eval-model", default=DEFAULT_EVAL_MODEL)
    args = cli.parse_args()
    try:
        detector = get_detector(args.ref_model, args.eval_model)
        report, chart = evaluate_dataset(args.dataset, detector, args.limit, args.seed, args.max_fpr)
        print_json(report, args.output)
        if args.plot is not None and chart is not None:
            plot_report(*chart, args.plot)
    except (OSError, ValueError, ImportError, RuntimeError) as error:
        print_error(error)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())