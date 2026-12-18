"""
обучает итоговый catboost на оценках базовых анализаторов.
используется отдельный зарезервированный набор; предсказания сохраняются для повторного запуска.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE_DIR / "analysis"))
from email_analyze import analyze_email_from_bytes, load_models
from fusion_analyze import BLOCKS, FEATURES, fingerprints, scores, vector
from model_utils import calculate_metrics, calibrate, read_dataset, save_json
from text_analyze import sigmoid


def training_groups(root):
    values = set()
    for name in ("catboost_metadata.json", "html_classifier.json", "image_classifier.json"):
        path = root / name
        if path.is_file():
            values.update(json.loads(path.read_text(encoding="utf-8")).get("train_groups", []))
    for model in ("multilingual", "spans", "image_net"):
        path = root / model / "train_groups.json"
        if not path.is_file():
            raise ValueError(f"нет обученной модели: {model}")
        values.update(json.loads(path.read_text(encoding="utf-8")))
    return values


def build_rows(dataset, root, cache):
    records = read_dataset(dataset)
    groups = training_groups(root)
    for row in records:
        if row["group_id"] in groups or groups.intersection(row["annotation"].get("image_groups", [])):
            raise ValueError("группа итогового обучения уже использовалась базовой моделью")
    signature = hashlib.sha256(json.dumps(fingerprints(root), sort_keys=True).encode()).hexdigest()
    cache.mkdir(parents=True, exist_ok=True)
    images, boosting = load_models(root)
    parts = {split: [] for split in ("train", "validation", "test")}
    for index, row in enumerate(records, 1):
        raw = row["path"].read_bytes()
        key = hashlib.sha256(raw + signature.encode()).hexdigest()
        path = cache / (key + ".json")
        if path.is_file():
            values = json.loads(path.read_text(encoding="utf-8"))
        else:
            report = analyze_email_from_bytes(raw, images, boosting, include_neural=True, include_learned=True,
                                              model_root=root, include_fusion=False)
            values = scores(report)
            save_json(path, values)
        parts[row["split"]].append((values, row["target"], row["weight"]))
        if index % 20 == 0:
            print(f"итоговые признаки: {index}/{len(records)}", flush=True)
    for block in BLOCKS:
        if {label for values, label, _ in parts["train"] if values[block] is not None} != {0, 1}:
            raise ValueError(f"для итоговой модели нужны оценки обоих классов: {block}")
    return parts


def train(dataset, root, cache, report_path):
    from catboost import CatBoostClassifier, Pool
    parts = build_rows(dataset, root, cache)
    pools = {split: Pool([vector(values) for values, _, _ in rows], label=[label for _, label, _ in rows],
                         weight=[weight for _, _, weight in rows], feature_names=list(FEATURES)) for split, rows in parts.items()}
    model = CatBoostClassifier(iterations=300, depth=4, learning_rate=.05, thread_count=2, random_seed=42, verbose=False,
                               allow_writing_files=False)
    model.fit(pools["train"])
    logits = [float(value) for value in model.predict(pools["validation"], prediction_type="RawFormulaVal")]
    labels, weights = [label for _, label, _ in parts["validation"]], [weight for _, _, weight in parts["validation"]]
    calibration = calibrate(logits, labels, weights)
    logits = model.predict(pools["test"], prediction_type="RawFormulaVal")
    probabilities = [sigmoid(calibration["weight"] * float(value) + calibration["bias"]) for value in logits]
    labels, weights = [label for _, label, _ in parts["test"]], [weight for _, _, weight in parts["test"]]
    metrics = calculate_metrics(probabilities, labels, weights, calibration["threshold"])
    folder = root / "fusion"
    if folder.exists():
        raise ValueError("итоговая модель уже существует; перенеси старую версию отдельно")
    folder.mkdir()
    model.save_model(str(folder / "model.json"), format="json")
    save_json(folder / "metadata.json", dict(feature_names=list(FEATURES), base_models=fingerprints(root),
              calibration=calibration, model_sha256=hashlib.sha256((folder / "model.json").read_bytes()).hexdigest(),
              dataset_sha256=hashlib.sha256((dataset / "annotations.jsonl").read_bytes()).hexdigest()))
    save_json(report_path, dict(test=metrics, validation=calibration["validation_metrics"], threshold=calibration["threshold"],
              counts={split: len(rows) for split, rows in parts.items()}, meets_quality_target=metrics["f1"] >= .7 and
              metrics["roc_auc"] >= .7 and metrics["fpr"] <= .2))
    from evaluate_project import chart
    chart(labels, probabilities, report_path.with_suffix(".png"), weights)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--dataset", required=True, type=Path)
    cli.add_argument("--models", type=Path, default=BASE_DIR / "models")
    cli.add_argument("--cache", type=Path, default=BASE_DIR / "training/data/fusion_cache")
    cli.add_argument("--report", type=Path, default=BASE_DIR / "training/reports/fusion_metrics.json")
    args = cli.parse_args()
    train(args.dataset, args.models, args.cache, args.report)
