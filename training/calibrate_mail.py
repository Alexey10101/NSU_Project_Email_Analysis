"""калибровка с ограничением ложных срабатываний на апрельских письмах и одна проверка порога на майских."""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
from data_io import load_records, data_identity
from learned_analyze import load_detector, smooth_scores, span_metrics
from model_utils import calibrate, calculate_metrics, save_json
from train_deep import scores_for
from text_analyze import sigmoid


def transform(raw, radius):
    logits, labels, weights, examples = raw
    if radius:
        examples = [(s, smooth_scores(v, radius), spans) for s, v, spans in examples]
        logits = [max(x for x in v if x is not None) for _, v, _ in examples]
    return logits, labels, weights, examples


def evaluate(raw, cal, rows):
    logits, labels, weights, examples = raw
    probs = [sigmoid(cal["weight"]*x+cal["bias"]) for x in logits]
    if len(probs) != len(rows):
        raise ValueError("unscored mail")
    def metrics(indices):
        return calculate_metrics([probs[i] for i in indices], [labels[i] for i in indices],
                                 [weights[i] for i in indices], cal["threshold"])
    langs = {}
    for lang in ("ru", "en"):
        indices = [i for i, row in enumerate(rows) if row["language"] == lang]
        langs[lang] = dict(count=len(indices), **metrics(indices))
    return metrics(range(len(rows))), langs


def run(task, models, output, reports):
    import torch
    parts = load_records([], [ROOT / "datasets/stage3/mail"], task)
    model, tokenizer, meta, device = load_detector(task, models)
    if device != "cuda" or data_identity(parts, task) != meta["dataset_sha256"]:
        raise ValueError("check GPU and dataset")
    ckpt = torch.load(models / task / "checkpoint-training.pt", map_location="meta", mmap=True, weights_only=True)
    if ckpt["identity"]["dataset"] != meta["dataset_sha256"] or ckpt["position"]["epoch"] != meta["settings"]["epochs"]:
        raise ValueError("incomplete checkpoint")
    def raw(split):
        return scores_for(parts[split], task, model, tokenizer, device, meta["max_length"], 4)
    val = raw("validation")
    best, candidates = None, {}
    for radius in ((0, 12, 32, 64) if task == "spans" else (0,)):
        scores = transform(val, radius)
        cal = calibrate(*scores[:3], max_fpr=.1)
        m = cal["validation_metrics"]
        rank = (m["f1"], m["roc_auc"], -m["fpr"], -radius)
        candidates[radius] = m
        if best is None or rank > best[0]:
            best = rank, radius, cal, scores
    _, radius, cal, validation = best
    meta["document_calibration"] = cal
    meta["smoothing_radius"] = radius
    char_val = None
    if task == "spans":
        # подбираем порог по всем символам валидации с исходным монотонным преобразованием.
        base = meta["calibration"]
        def measure(t):
            c = dict(base, threshold=t)
            return span_metrics(validation[3], c)["char_f1"], t
        char_val, t = max(measure(i/100) for i in range(1, 100))
        meta["calibration"] = dict(weight=base["weight"], bias=base["bias"], threshold=t,
                                   fitted_on="validation", usable=char_val>0, validation_char_f1=char_val)
    else:
        meta["calibration"] = cal
    target = output / task
    target.mkdir(parents=True, exist_ok=True)
    for path in (models / task).iterdir():
        if path.is_file() and path.name not in ("metadata.json", "checkpoint-training.pt"):
            dest = target / path.name
            if not dest.exists():
                dest.hardlink_to(path)
            elif not dest.samefile(path):
                raise ValueError("different source weights")
    save_json(target / "metadata.json", meta)
    test = transform(raw("test"), radius)
    metrics, languages = evaluate(test, cal, parts["test"])
    result = dict(test=metrics, validation=cal["validation_metrics"], threshold=cal["threshold"],
                  by_language=languages, dataset_sha256=meta["dataset_sha256"], reused_test=True,
                  checkpoint=ckpt["position"], smoothing_radius=radius, validation_candidates=candidates,
                  max_validation_fpr=.1, splits={k: dict(emails=len(v), groups=len({r["group"] for r in v}))
                                                for k,v in parts.items()})
    if task == "spans":
        result.update(localization=span_metrics(test[3], meta["calibration"]),
                      char_threshold=t, validation_char_f1=char_val)
    save_json(reports / (task + "_conservative.json"), result)
    print(task, radius, metrics, result.get("localization"), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--models", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--reports", type=Path, required=True)
    args = cli.parse_args()
    for task in ("spans", "multilingual"):
        run(task, args.models, args.output, args.reports)
