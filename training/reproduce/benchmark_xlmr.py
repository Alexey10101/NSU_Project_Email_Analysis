from pathlib import Path
from collections import Counter
import csv
import json
import sys

repo, data, baseline, candidate, reports = map(Path, sys.argv[1:])
sys.path[:0] = [str(repo / folder) for folder in ("analysis", "training")]
from data_io import load_records, data_identity
from fragment_analyze import analyze
from learned_analyze import load_detector, span_metrics
from model_utils import calibrate, calculate_metrics, save_json
from train_deep import scores_for, metrics_for

sources = {
    "multilingual": {"LLMTrace Classification": ([repo / "datasets/training_sources/llmtrace"], []),
                       "PASTED": ([], [data / "pasted"]), "Multilingual": ([], [data / "multilingual"])},
    "spans": {"LLMTrace Detection": ([repo / "datasets/training_sources/llmtrace_spans"], []),
              "PASTED": ([], [data / "pasted"]), "Multilingual": ([], [data / "multilingual"])},
}


def score(subset, task, model, tokenizer, device, meta):
    result = scores_for(subset, task, model, tokenizer, device, meta["max_length"], 4)
    if len(result[0]) != len(subset):
        raise ValueError(f"{task} omitted {len(subset) - len(result[0])} scores in common test")
    return result


output = []
for task, fallback in sources.items():
    datasets = {name: load_records(data_roots, folders, task) for name, (data_roots, folders) in fallback.items()}
    for version, root in (("baseline", baseline), ("stage2", candidate)):
        model, tokenizer, meta, device = load_detector(task, root)
        native = meta["document_calibration"]
        normalization = {"native": native}
        by_source = {}
        if task == "multilingual":
            combined = [[], [], []]
            for name in ("Multilingual", "PASTED", "LLMTrace Classification"):
                val, y, w, _ = score(datasets[name]["validation"], task, model, tokenizer, device, meta)
                combined[0].extend(val)
                combined[1].extend(y)
                combined[2].extend(w)
            normalization["validation_fpr10"] = calibrate(*combined, max_fpr=.10)
        for name, split in datasets.items():
            subset = split["test"]
            logits, labels, weights, examples = score(subset, task, model, tokenizer, device, meta)
            for calibration, cal in normalization.items():
                values, probabilities = metrics_for(logits, labels, weights, cal)
                by_language = {}
                for lang in sorted({row["language"] for row in subset}):
                    ix = [i for i, row in enumerate(subset) if row["language"] == lang]
                    if {labels[i] for i in ix} == {0, 1}:
                        by_language[lang] = dict(n=len(ix), **calculate_metrics([probabilities[i] for i in ix],
                                         [labels[i] for i in ix], [weights[i] for i in ix], cal["threshold"]))
                chars = span_metrics(examples, meta["calibration"]) if task == "spans" else None
                row = dict(task=task, version=version, dataset=name, calibration=calibration, n=len(logits),
                           groups=len({item["group"] for item in subset}), test=values, threshold=cal["threshold"],
                           by_language=by_language, localization=chars, test_and_training_input_id=data_identity(split, task))
                output.append(row)
                print(task, version, name, calibration, len(logits), round(values["f1"], 4), round(values["fpr"], 4), flush=True)
        load_detector.cache_clear()
        del model, tokenizer

save_json(reports / "xlmr_common_benchmark.json", {"results":output})
with (reports / "xlmr_common_benchmark.csv").open("w", encoding="utf-8-sig", newline="") as file:
    fields = ("task", "version", "dataset", "calibration", "n", "groups", "f1", "roc_auc", "fpr", "char_f1")
    writer = csv.DictWriter(file, fieldnames=fields)
    writer.writeheader()
    for row in output:
        writer.writerow(dict({k:row[k] for k in fields[:6]}, **{k: row["test"][k] for k in fields[6:9]},
                             char_f1=(row["localization"] or {}).get("char_f1")))
