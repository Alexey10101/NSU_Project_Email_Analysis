"""проверка сохранённой цепочки анализа на письмах из отдельного месяца с готовыми параметрами."""
import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
from data_io import json_rows, text_key
from email_analyze import analyze_email_from_bytes, load_models
from fusion_analyze import load_fusion
from learned_analyze import span_labels
from model_utils import calculate_metrics, save_json
from parser import EmailParser


def evaluate(models, reports, cache):
    import torch
    if not torch.cuda.is_available():
        raise ValueError("CUDA required")
    base = ROOT / "datasets/stage3"
    known, texts = set(), set()
    parser = EmailParser()
    for r in json_rows(base / "mail"):
        known.update([r["group_id"], r["source_sha256"]])
        texts.add(text_key(parser.parse_from_bytes((base / "mail" / r["file"]).read_bytes()).text_plain))
    data = base / "june"
    rows = list(json_rows(data))
    counts = Counter((r["group_id"], r["ai_label"]) for r in rows)
    if not rows or any(counts[g, 0] != 1 or counts[g, 1] != 1 for g, _ in counts):
        raise ValueError("incomplete pairs")
    images, boosting = load_models(models)
    _, meta = load_fusion(models)
    signature = hashlib.sha256(json.dumps(meta, sort_keys=True).encode()).hexdigest()
    for i, r in enumerate(rows):
        if r["split"] != "test" or r["group_id"] in known or r["source_sha256"] in known:
            raise ValueError("holdout overlaps development")
        raw = (data / r["file"]).read_bytes()
        text = parser.parse_from_bytes(raw).text_plain
        if text_key(text) in texts:
            raise ValueError("duplicate text")
        texts.add(text_key(text))
        file = cache / (hashlib.sha256(raw + signature.encode()).hexdigest() + ".json")
        if not file.exists():
            result = analyze_email_from_bytes(raw, images, boosting, include_neural=True, include_learned=True,
                                              model_root=models)
            if result["overall"]["method"] != "fusion_catboost":
                raise ValueError("no ensemble")
            out = {}
            for task in ("spans", "multilingual", "overall"):
                block = result[task]
                if block["status"] != "ok":
                    raise ValueError("unscored mail")
                out[task] = dict(p=block["ai_index"], threshold=block["threshold"],
                                 flagged=block["verdict"].startswith("AI-"))
            out["regions"] = [(s["start"], s["end"]) for s in result["spans"]["regions"]]
            save_json(file, out)
        r["result"] = json.loads(file.read_text("utf8"))
        y = span_labels(len(text), [(s["start"], s["end"]) for s in r["generated_spans"]])
        pred = span_labels(len(text), r["result"]["regions"])
        r["chars"] = Counter(zip(y, pred))
        if (i+1) % 40 == 0:
            print(i+1, flush=True)
    for task in ("spans", "multilingual", "overall"):
        threshold, = {r["result"][task]["threshold"] for r in rows}
        def measure(selected):
            scores = [r["result"][task] for r in selected]
            if any((v["p"] >= threshold) != v["flagged"] for v in scores):
                raise ValueError("rounded probability changed decision")
            return calculate_metrics([v["p"] for v in scores], [r["ai_label"] for r in selected], threshold=threshold)
        def localization(selected):
            c = sum((r["chars"] for r in selected), Counter())
            tp, fp, fn, tn = c[1, 1], c[0, 1], c[1, 0], c[0, 0]
            return dict(char_f1=2*tp/(2*tp+fp+fn) if tp else 0., char_precision=tp/(tp+fp) if tp else 0.,
                        char_recall=tp/(tp+fn) if tp else 0., confusion=dict(tp=tp, fp=fp, fn=fn, tn=tn))
        result = dict(test=measure(rows), n=len(rows), groups=len(counts)//2, by_language={}, threshold=threshold,
                      model_id=signature, annotations_sha256=hashlib.sha256((data/"annotations.jsonl").read_bytes()).hexdigest(),
                      frozen=True, disjoint_groups_sources_and_text=True)
        for lang in ("ru", "en"):
            subset = [r for r in rows if r["language"] == lang]
            item = dict(count=len(subset), groups=len(subset)//2, **measure(subset))
            if task == "spans":
                item["localization"] = localization(subset)
            result["by_language"][lang] = item
        if task == "spans":
            result["localization"] = localization(rows)
        save_json(reports / ("june_" + task + ".json"), result)
        print(task, result["test"], result.get("localization"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--models", type=Path, required=True)
    cli.add_argument("--reports", type=Path, required=True)
    cli.add_argument("--cache", type=Path, required=True)
    args = cli.parse_args()
    evaluate(args.models, args.reports, args.cache)
