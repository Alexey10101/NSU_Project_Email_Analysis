"""сравнение сохранённых входов ансамбля на валидации с возможностью учесть оценки английских абзацев."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

from catboost import CatBoostClassifier, Pool

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
from fusion_analyze import BLOCKS, feature_names, fingerprints, load_fusion, paragraph_score, vector
from model_utils import calculate_metrics, calibrate, read_dataset, save_json, split_summary
from parser import EmailParser
from text_analyze import sigmoid
from train_fusion import training_groups


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read_inputs(stage, local, adapted):
    dataset = ROOT / "datasets/stage2/fusion"
    models = stage / "models"
    records = read_dataset(dataset)
    blocked = training_groups(models)
    paragraph_data = ROOT / "datasets/stage2/pasted/annotations.jsonl"
    if sha(paragraph_data.read_bytes()) != json.loads((models / "paragraphs.json").read_text("utf8"))["dataset_sha256"]:
        raise ValueError("unexpected paragraph training set")
    blocked.update(json.loads(s)["group_id"] for s in paragraph_data.read_text("utf8").splitlines())
    signature = sha(json.dumps(fingerprints(models), sort_keys=True).encode())
    if local:
        from html_local import score
        trained = ROOT / "datasets/stage2/html_legacy/annotations.jsonl"
        if sha(trained.read_bytes()) != json.loads((local / "html_local.json").read_text("utf8"))["dataset_sha256"]:
            raise ValueError("unexpected HTML training set")
        blocked.update(json.loads(s)["group_id"] for s in trained.read_text("utf8").splitlines())
    if adapted:
        from learned_analyze import analyze_text
        for task in ("spans", "multilingual"):
            blocked.update(json.loads((adapted / task / "train_groups.json").read_text("utf8")))
    for row in records:
        if row["group_id"] in blocked or blocked.intersection(row["annotation"].get("image_groups", [])):
            raise ValueError("group used for base training")
        raw = row["path"].read_bytes()
        key = sha(raw + signature.encode())
        row["scores"] = json.loads((stage / "fusion-cache" / (key + ".json")).read_text("utf8"))
        msg = EmailParser().parse_from_bytes(raw)
        if local:
            row["scores"]["html_local"] = score(msg, local)
        text = msg.text_plain or msg.extracted_text_from_html or ""
        if adapted:
            for task in ("spans", "multilingual"):
                row["scores"][task] = analyze_text(text, task, adapted)["ai_index"]
        row["scores"]["paragraphs"] = paragraph_score(text, models)
    return records, sha((dataset / "annotations.jsonl").read_bytes())


def make_pool(rows, blocks):
    return Pool([vector(r["scores"], blocks) for r in rows], label=[r["target"] for r in rows],
                weight=[r["weight"] for r in rows], feature_names=feature_names(blocks))


def train(stage, output, reports, local, adapted):
    records, digest = read_inputs(stage, local, adapted)
    splits = split_summary(records)
    parts = {s: [r for r in records if r["split"] == s] for s in splits}
    val = parts["validation"]
    candidates = {}
    best = None
    settings = dict(iterations=200, depth=3, learning_rate=.04, l2_leaf_reg=8, random_seed=42)
    extras = [(), ("paragraphs",)]
    if local:
        extras.append(("html_local",))
    for extra in extras:
        for excluded in ((), ("html",), ("fast",), ("html", "fast")):
            name = (extra[0] if extra else "base") + ("-no-" + "-".join(excluded) if excluded else "")
            blocks = tuple(b for b in BLOCKS + extra if b not in excluded)
            model = CatBoostClassifier(**settings, thread_count=2, verbose=False, allow_writing_files=False)
            model.fit(make_pool(parts["train"], blocks))
            folder = output / "candidates" / name
            folder.mkdir(parents=True, exist_ok=True)
            file = folder / "model.json"
            model.save_model(str(file), format="json")
            model = CatBoostClassifier().load_model(str(file), format="json")
            logits = model.predict(make_pool(val, blocks), prediction_type="RawFormulaVal").tolist()
            cal = calibrate(logits, [r["target"] for r in val], [r["weight"] for r in val],
                            max_fpr=.10 if adapted else .20)
            metrics = cal["validation_metrics"]
            candidates[name] = dict(blocks=blocks, validation=metrics, threshold=cal["threshold"])
            rank = (metrics["f1"], metrics["roc_auc"], -metrics["fpr"], -len(blocks))
            if best is None or rank > best[0]:
                best = rank, name, blocks, cal, file
            print(name, *(round(metrics[k], 4) for k in ("f1", "roc_auc", "fpr")))
    previous = json.loads((ROOT / "training/reports/rtx3060-fusion-tuning/fusion_metrics.json").read_text("utf8"))
    for k in ("f1", "roc_auc", "fpr"):
        if not adapted and abs(previous["validation"][k] - candidates["base"]["validation"][k]) > 1e-8:
            raise ValueError("old validation not reproduced")
    _, name, blocks, cal, file = best
    root = output / "models"
    folder = root / "fusion"
    folder.mkdir(parents=True, exist_ok=False)
    hashes = fingerprints(stage / "models", blocks)
    for key in hashes:
        if adapted and key.startswith(("spans/", "multilingual/")):
            continue
        target = root / key
        target.parent.mkdir(parents=True, exist_ok=True)
        target.hardlink_to(stage / "models" / key)
    if adapted:
        for task in ("spans", "multilingual"):
            (root / task).mkdir()
            for src in (adapted / task).iterdir():
                if src.is_file() and src.name != "checkpoint-training.pt":
                    (root / task / src.name).hardlink_to(src)
        hashes = fingerprints(root, blocks)
    if "html_local" in blocks:
        path = root / "html_local.json"
        path.write_bytes((local / "html_local.json").read_bytes())
        hashes["html_local.json"] = sha(path.read_bytes())
    (folder / "model.json").write_bytes(file.read_bytes())
    save_json(folder / "metadata.json", dict(feature_names=feature_names(blocks), base_models=hashes,
              calibration=cal, dataset_sha256=digest, model_sha256=sha(file.read_bytes())))
    saved, meta = load_fusion(root)
    test = parts["test"]
    logits = saved.predict(make_pool(test, blocks), prediction_type="RawFormulaVal")
    probs = [sigmoid(cal["weight"] * x + cal["bias"]) for x in logits.tolist()]
    labels = [r["target"] for r in test]
    metrics = calculate_metrics(probs, labels, [r["weight"] for r in test], cal["threshold"])
    methods = {}
    for p, r in zip(probs, test):
        key = r["annotation"]["generation_method"]
        item = methods.setdefault(key, dict(n=0, flagged=0))
        item["n"] += 1
        item["flagged"] += int(p >= cal["threshold"])
    support = {s: sum(r["scores"]["paragraphs"] is not None for r in parts[s]) for s in parts}
    report = dict(selected=name, candidates=candidates, validation=cal["validation_metrics"],
                  threshold=cal["threshold"], test=metrics, test_by_method=methods, splits=splits,
                  paragraph_coverage=support, dataset_sha256=digest, model_sha256=meta["model_sha256"],
                  settings=settings, max_validation_fpr=cal["max_fpr"], adapted=bool(adapted), reused_test_from="rtx3060-stage2", selection="validation F1, AUC, lower FPR, fewer blocks",
                  passes_thresholds=metrics["f1"] >= .7 and metrics["roc_auc"] >= .7 and metrics["fpr"] <= .2)
    save_json(reports / "fusion_metrics.json", report)
    print("Selected:", name, metrics, methods, support)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--stage", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--reports", type=Path, required=True)
    cli.add_argument("--local-html", type=Path)
    cli.add_argument("--adapted", type=Path)
    args = cli.parse_args()
    train(args.stage, args.output, args.reports, args.local_html, args.adapted)
