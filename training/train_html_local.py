"""Experimental HTML edit classifier. Only decoded text and DOM features, no MIME metadata."""
import argparse
import hashlib
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
from model_utils import calculate_metrics, calibrate, read_dataset, save_json, split_summary
from parser import EmailParser
from html_local import features, score
from text_analyze import sigmoid


def train(model_dir, reports):
    dataset = ROOT / "datasets/stage2/html_legacy"
    records = read_dataset(dataset)
    parts = defaultdict(list)
    for row in records:
        row["features"] = features(EmailParser().parse_from_bytes(row["path"].read_bytes()))
        parts[row["split"]].append(row)
    keys = list(records[0]["features"])
    def matrix(rows):
        return np.array([[r["features"][k] for k in keys] for r in rows])
    def labels(rows):
        return [r["target"] for r in rows]
    def weights(rows):
        return [r["weight"] for r in rows]
    tr, val = parts["train"], parts["validation"]
    scaler = StandardScaler().fit(matrix(tr), sample_weight=weights(tr))
    x = scaler.transform(matrix(tr))
    human = {r["group_id"]: f for f, r in zip(x, tr) if not r["target"]}
    differences = np.array([f - human[r["group_id"]] for f, r in zip(x, tr) if r["target"]])
    w = weights([r for r in tr if r["target"]])
    runs = {}
    best = None
    for name in ("ordinary", "paired"):
        clf = LogisticRegression(C=.25, max_iter=500)
        if name == "ordinary":
            clf.fit(x, labels(tr), sample_weight=weights(tr))
        else:
            clf.fit(np.vstack([differences, -differences]), [1]*len(w) + [0]*len(w), sample_weight=w+w)
        scores = clf.decision_function(scaler.transform(matrix(val))).tolist()
        cal = calibrate(scores, labels(val), weights(val))
        metrics = runs[name] = cal["validation_metrics"]
        rank = (metrics["f1"], metrics["roc_auc"], -metrics["fpr"])
        if best is None or rank > best[0]:
            best = rank, name, clf, cal
    _, name, clf, cal = best
    test = parts["test"]
    scores = clf.decision_function(scaler.transform(matrix(test)))
    probs = [sigmoid(cal["weight"] * s + cal["bias"]) for s in scores.tolist()]
    metrics = calculate_metrics(probs, labels(test), weights(test), cal["threshold"])
    digest = hashlib.sha256((dataset/"annotations.jsonl").read_bytes()).hexdigest()
    save_json(model_dir / "html_local.json", dict(keys=keys, mean=scaler.mean_.tolist(), scale=scaler.scale_.tolist(),
              weights=clf.coef_[0].tolist(), bias=float(clf.intercept_[0]), calibration=cal, dataset_sha256=digest))
    save_json(reports / "html_local.json", dict(validation=cal["validation_metrics"], test=metrics, selected=name,
              candidates=runs, threshold=cal["threshold"], splits=split_summary(records), dataset_sha256=digest,
              reused_test_from="rtx3060-stage2", experimental=True))
    holdout = [r for r in read_dataset(ROOT / "datasets/stage2/fusion")
               if r["annotation"]["generation_method"] in ("original", "local_partial_html_edit")]
    sources = {r["annotation"]["source_sha256"] for r in records}
    if sources & {r["annotation"]["source_sha256"] for r in holdout}:
        raise ValueError("HTML source overlap")
    counts = Counter((r["group_id"], r["target"]) for r in holdout)
    hw = [1 / counts[r["group_id"], r["target"]] for r in holdout]
    def predict(rows):
        return [score(EmailParser().parse_from_bytes(r["path"].read_bytes()), model_dir) for r in rows]
    if not np.allclose(predict(test), probs, rtol=0, atol=1e-10):
        raise ValueError("HTML reload mismatch")
    extra = calculate_metrics(predict(holdout), labels(holdout), hw, cal["threshold"])
    save_json(reports / "html_reserve.json", dict(test=extra, n=len(holdout), groups=len(counts)//2,
              threshold=cal["threshold"], dataset_sha256=digest, experimental=True,
              note="All original and edited HTML groups reserved for fusion; no image variants"))
    print(name, metrics, extra)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--reports", type=Path, required=True)
    args = cli.parse_args()
    train(args.output, args.reports)
