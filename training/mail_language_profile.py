"""калибровка по старым оригиналам и одна проверка готового профиля для русского и английского на июльских письмах."""
import argparse
import hashlib
import json
import math
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
from data_io import json_rows, text_key
from learned_analyze import analyze_text, span_labels
from mail_specialist import fingerprint, load_profile, predict
from model_utils import calculate_metrics, save_json
from parser import EmailParser

DATA = ROOT / "datasets/stage3"


def calibrate(models, reports):
    source = DATA / "controls.json"
    controls = json.loads(source.read_text("utf8"))
    scores = {"ru": [], "en": []}
    for r in controls:
        if r["ai_label"] != 0 or r["split"] != "calibration":
            raise ValueError("unexpected control")
        scores[r["language"]].append(analyze_text(r["text"], "spans", models)["ai_index"])
    thresholds, counts = {}, {}
    for lang, values in scores.items():
        n = len(values)
        k = math.ceil(.85 * (n + 1))
        if k > n or n < 60:
            raise ValueError("insufficient controls")
        # берём ближайшую оценку выше эмпирического квантиля с точностью до шести знаков.
        t = round(sorted(values)[k-1] + .000001, 6)
        if t > 1:
            raise ValueError("no feasible threshold")
        thresholds[lang] = t
        counts[lang] = dict(n=n, fpr=sum(x >= t for x in values)/n)
    profile = dict(thresholds=thresholds, controls=counts, sha256=fingerprint(models),
                   controls_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                   quantile=.85, scope="RU/EN plain mail only", calibration_positives=0)
    save_json(models / "mail_thresholds.json", profile)
    save_json(reports / "mail_thresholds.json", profile)
    print("Fixed thresholds:", thresholds, counts, flush=True)


def evaluate(models, reports):
    profile = load_profile(models)
    folder = DATA / "july"
    controls = json.loads((DATA/"controls.json").read_text("utf8"))
    previous = {r["group_id"] for r in controls} | {r["source_sha256"] for r in controls}
    texts = {text_key(r["text"]) for r in controls}
    parser = EmailParser()
    for part in ("mail", "june"):
        for r in json_rows(DATA / part):
            previous.update([r["group_id"], r["source_sha256"]])
            texts.add(text_key(parser.parse_from_bytes((DATA / part / r["file"]).read_bytes()).text_plain))
    rows = list(json_rows(folder))
    counts = Counter((r["group_id"], r["ai_label"]) for r in rows)
    if not rows or any(counts[g, 0] != 1 or counts[g, 1] != 1 for g, _ in counts):
        raise ValueError("incomplete pairs")
    for row in rows:
        raw = (folder / row["file"]).read_bytes()
        text = parser.parse_from_bytes(raw).text_plain
        if row["split"] != "test" or row["group_id"] in previous or row["source_sha256"] in previous or text_key(text) in texts:
            raise ValueError("overlap")
        texts.add(text_key(text))
        score = predict(raw, models, profile)
        if score["status"] != "ok" or score["language"] != row["language"]:
            raise ValueError("unsupported example")
        row["score"] = score
        y = span_labels(len(text), [(s["start"], s["end"]) for s in row["generated_spans"]])
        pred = span_labels(len(text), [(s["start"], s["end"]) for s in score["regions"]])
        row["chars"] = Counter(zip(y, pred))

    def measure(selected):
        labels = [r["ai_label"] for r in selected]
        ps = [r["score"]["ai_index"] for r in selected]
        flags = [int(r["score"]["verdict"] == "AI-Edited") for r in selected]
        metrics = calculate_metrics(flags, labels)
        raw = calculate_metrics(ps, labels)
        metrics.update(roc_auc=raw["roc_auc"], brier=raw["brier"])
        c = sum((r["chars"] for r in selected), Counter())
        tp, fp, fn, tn = c[1, 1], c[0, 1], c[1, 0], c[0, 0]
        loc = dict(char_f1=2*tp/(2*tp+fp+fn) if tp else 0., char_precision=tp/(tp+fp) if tp else 0.,
                   char_recall=tp/(tp+fn) if tp else 0., confusion=dict(tp=tp, fp=fp, fn=fn, tn=tn))
        return metrics, loc

    metrics, loc = measure(rows)
    report = dict(test=metrics, localization=loc, thresholds=profile["thresholds"], by_language={},
                  n=len(rows), groups=len(counts)//2, frozen=True, disjoint_groups_sources_and_text=True,
                  annotations_sha256=hashlib.sha256((folder/"annotations.jsonl").read_bytes()).hexdigest(),
                  meets_quality_target=metrics["f1"] >= .7 and metrics["roc_auc"] >= .7 and metrics["fpr"] <= .2
                  and loc["char_f1"] >= .6)
    for lang, threshold in profile["thresholds"].items():
        sub = [r for r in rows if r["language"] == lang]
        m, l = measure(sub)
        report["by_language"][lang] = dict(count=len(sub), groups=len(sub)//2, localization=l, threshold=threshold, **m)
    save_json(reports / "july_spans.json", report)
    # применяем апрельский порог к тем же июльским оценкам с готовыми предсказаниями и весами.
    threshold = json.loads((models / "spans/metadata.json").read_text("utf8"))["document_calibration"]["threshold"]
    for row in rows:
        row["score"]["verdict"] = "AI-Edited" if row["score"]["ai_index"] >= threshold else "Human-Written"
    control = dict(report, threshold=threshold, test=measure(rows)[0], by_language={})
    control.pop("thresholds")
    m = control["test"]
    control["meets_quality_target"] = m["f1"] >= .7 and m["roc_auc"] >= .7 and m["fpr"] <= .2 and loc["char_f1"] >= .6
    for lang in profile["thresholds"]:
        sub = [r for r in rows if r["language"] == lang]
        m, l = measure(sub)
        control["by_language"][lang] = dict(count=len(sub), groups=len(sub)//2, localization=l, threshold=threshold, **m)
    save_json(reports / "july_control.json", control)
    print("Control", control["test"], flush=True)
    print("July", metrics, loc, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("step", choices=("calibrate", "evaluate"))
    cli.add_argument("--models", type=Path, required=True)
    cli.add_argument("--reports", type=Path, required=True)
    args = cli.parse_args()
    import torch
    if not torch.cuda.is_available():
        raise ValueError("CUDA required")
    (calibrate if args.step == "calibrate" else evaluate)(args.models, args.reports)
