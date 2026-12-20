from pathlib import Path
import hashlib
import json
import shutil
import sys

repo, stage, work, reports = map(Path, sys.argv[1:])
sys.path[:0] = [str(repo / folder) for folder in ("analysis", "training")]
from catboost import CatBoostClassifier, Pool
from fusion_analyze import FEATURES, fingerprints, load_fusion, vector
from model_utils import calibrate, calculate_metrics, read_dataset, save_json
from text_analyze import sigmoid
from train_fusion import build_rows

dataset = repo / "datasets" / "stage2" / "fusion"
base_models = stage / "models"
cache = stage / "fusion-cache"
base_fingerprints = fingerprints(base_models)
signature = hashlib.sha256(json.dumps(base_fingerprints, sort_keys=True).encode()).hexdigest()
records = read_dataset(dataset)
for row in records:
    key = hashlib.sha256(row["path"].read_bytes() + signature.encode()).hexdigest()
    if not (cache / (key + ".json")).is_file():
        raise FileNotFoundError(f"Кэш прежнего прогона неполон: {key}")
parts = build_rows(dataset, base_models, cache)
pools = {split: Pool([vector(values) for values, _, _ in rows],
                    label=[label for _, label, _ in rows], weight=[w for _, _, w in rows],
                    feature_names=list(FEATURES)) for split, rows in parts.items()}

options = (
    ("stage2-recipe", dict(iterations=300, depth=4, learning_rate=.05, l2_leaf_reg=3)),
    ("depth2", dict(iterations=200, depth=2, learning_rate=.04, l2_leaf_reg=8)),
    ("depth3", dict(iterations=200, depth=3, learning_rate=.04, l2_leaf_reg=8)),
    ("depth4-regularized", dict(iterations=200, depth=4, learning_rate=.035, l2_leaf_reg=12)),
)
val_labels = [label for _, label, _ in parts["validation"]]
val_weights = [w for _, _, w in parts["validation"]]
results = {}
best_rank, best = None, None
for name, settings in options:
    model = CatBoostClassifier(**settings, thread_count=2, random_seed=42, verbose=False, allow_writing_files=False)
    model.fit(pools["train"])
    validation_logits = [float(p) for p in model.predict(pools["validation"], prediction_type="RawFormulaVal")]
    cal = calibrate(validation_logits, val_labels, val_weights)
    val = cal["validation_metrics"]
    ranks = (val["f1"], val["roc_auc"], -val["fpr"], -settings["depth"])
    results[name] = dict(settings=settings, evaluation=val, threshold=cal["threshold"])
    if best_rank is None or ranks > best_rank:
        best_rank, best = ranks, (name, model, cal)

name, model, cal = best
logits = model.predict(pools["test"], prediction_type="RawFormulaVal")
probabilities = [sigmoid(cal["weight"] * float(logit) + cal["bias"]) for logit in logits]
test = calculate_metrics(probabilities, [label for _, label, _ in parts["test"]],
                         [w for _, _, w in parts["test"]], cal["threshold"])
original = json.loads((repo / "training" / "reports" / "rtx3060-stage2" / "fusion_metrics.json").read_text(encoding="utf-8"))
for field in ("f1", "fpr", "roc_auc"):
    if abs(results["stage2-recipe"]["evaluation"][field] - original["validation"][field]) > 1e-8:
        raise ValueError(f"Рецепт второго этапа не воспроизвёл валидационную метрику {field}")

root = work / "models"
for relative in base_fingerprints:
    source, target = base_models / relative, root / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        target.hardlink_to(source)
assert fingerprints(root) == base_fingerprints
folder = root / "fusion"
folder.mkdir(parents=True, exist_ok=True)
model_file = folder / "model.json"
model.save_model(str(model_file), format="json")
save_json(folder / "metadata.json", dict(feature_names=list(FEATURES), base_models=base_fingerprints,
                    calibration=cal, model_sha256=hashlib.sha256(model_file.read_bytes()).hexdigest(),
                    dataset_sha256=hashlib.sha256((dataset/"annotations.jsonl").read_bytes()).hexdigest()))
saved, _ = load_fusion(root)
saved_logits = saved.predict(pools["test"], prediction_type="RawFormulaVal")
max_delta = max(abs(float(a) - float(b)) for a, b in zip(logits, saved_logits))
if max_delta > 1e-10:
    raise ValueError(f"Изменились предсказания при загрузке модели: {max_delta}")
saved_probabilities = [sigmoid(cal["weight"] * float(logit) + cal["bias"]) for logit in saved_logits]
if any((a >= cal["threshold"]) != (b >= cal["threshold"]) for a, b in zip(probabilities, saved_probabilities)):
    raise ValueError("Изменились решения модели после загрузки")
test = calculate_metrics(saved_probabilities, [label for _, label, _ in parts["test"]],
                         [w for _, _, w in parts["test"]], cal["threshold"])
splits = {split: dict(emails=len(parts[split]), groups=len({r["group_id"] for r in records if r["split"] == split}))
          for split in parts}
report = dict(selected=name, validation=cal["validation_metrics"], test=test, threshold=cal["threshold"], splits=splits,
              reused_test_from="rtx3060-stage2", candidates=results, artifact_prediction_max_delta=max_delta,
              metric_selection="F1 on validation, then ROC-AUC, then lower FPR; FPR limit 0.20",
              passes_thresholds=test["f1"] >= .7 and (test["roc_auc"] or 0) >= .7 and test["fpr"] <= .2)
save_json(reports / "fusion_metrics.json", report)
save_json(reports / "metrics_manifest.json", {"models": [dict(model="fusion-catboost", variant="validation-selected",
          training_datasets=["Multilingual", "HTML_AI/data_v2", "Tiny-GenImage"],
          test_dataset="Fusion (held-out mail and attached images)", unit="email", report="fusion_metrics.json")]})
print(json.dumps(dict(selected=name, validation=cal["validation_metrics"], test=test,
                      baseline=original["test"], test_groups=splits["test"]["groups"]), ensure_ascii=False))
