"""проверка готовой модели на письмах из отдельного периода с фиксированным порогом."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
from email_analyze import analyze_email_from_bytes, load_models
from fusion_analyze import load_fusion, scores, vector, model_blocks
from model_utils import read_dataset, calculate_metrics, save_json
from text_analyze import sigmoid


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def run(root, reports, cache):
    import torch
    if not torch.cuda.is_available():
        raise ValueError("CUDA required")
    images, boosting = load_models(root)
    model, meta = load_fusion(root)
    blocks = model_blocks(meta["feature_names"])
    cal = meta["calibration"]
    thresholds = {"frozen_fusion": cal["threshold"]}
    for name in ("multilingual", "spans"):
        thresholds[name] = read(root / name / "metadata.json")["document_calibration"]["threshold"]
    data = ROOT / "datasets/stage3/mail"
    rows = [r for r in read_dataset(data) if r["split"] == "test"]
    results = []
    for i, row in enumerate(rows):
        raw = row["path"].read_bytes()
        key = hashlib.sha256(raw + meta["model_sha256"].encode()).hexdigest()
        file = cache / (key + ".json")
        if not file.exists():
            report = analyze_email_from_bytes(raw, images, boosting, include_neural=True, include_learned=True,
                                              model_root=root)
            overall = report["overall"]
            if overall["method"] != "fusion_catboost" or overall["status"] != "ok":
                raise ValueError("fusion unavailable")
            values = scores(report)
            logit = float(model.predict([vector(values, blocks)], prediction_type="RawFormulaVal")[0])
            p = sigmoid(cal["weight"]*logit + cal["bias"])
            if abs(p - overall["ai_index"]) > 1e-6 or (p >= cal["threshold"]) != (overall["verdict"] == "AI-Generated"):
                raise ValueError("inference mismatch")
            save_json(file, dict(frozen_fusion=p, multilingual=values["multilingual"], spans=values["spans"]))
        results.append(read(file))
        if (i+1) % 40 == 0:
            print(i+1, flush=True)
    for name, threshold in thresholds.items():
        def measure(subset):
            return calculate_metrics([results[i][name] for i in subset], [rows[i]["target"] for i in subset],
                                     threshold=threshold)
        groups = len({r["group_id"] for r in rows})
        by_language = {}
        for lang in ("ru", "en"):
            indices = [i for i, r in enumerate(rows) if r["annotation"]["language"] == lang]
            by_language[lang] = dict(count=len(indices), **measure(indices))
        result = dict(test=measure(range(len(rows))), by_language=by_language, n=len(rows), groups=groups,
                      annotations_sha256=read(data/"manifest.json")["annotations_sha256"],
                      threshold=threshold, adjusted_on_new_mail=False)
        save_json(reports / ("reference_" + name + ".json"), result)
        print(name, result["test"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--models", type=Path, required=True)
    cli.add_argument("--reports", type=Path, required=True)
    cli.add_argument("--cache", type=Path, required=True)
    args = cli.parse_args()
    run(args.models, args.reports, args.cache)
