from collections import defaultdict
from pathlib import Path
import json
import random
import sys

repo, stage, data, models, reports = map(Path, sys.argv[1:])
sys.path[:0] = [str(repo / folder) for folder in ("analysis", "training", "scripts")]
from boosting_analyze import BoostingClassifier
from build_table import build_meta_dataset
from evaluate_project import boosting_probabilities
from model_utils import calibrate, calculate_metrics, read_dataset, save_json
from neural_analyze import DEFAULT_EVAL_MODEL, DEFAULT_REF_MODEL, DEFAULT_PERTURBATIONS, DEFAULT_SEED
from neural_cache import CachedDetector
from prepare_fusion_data import write_set
from text_analyze import sigmoid
from train_boosting import read_table, train_model

sample = data / "fast_pasted"
if not (sample / "manifest.json").is_file():
    groups = defaultdict(list)
    for row in read_dataset(data / "pasted"):
        groups[row["group_id"]].append(row)
    result = []
    for split in ("train", "validation", "test"):
        names = sorted(g for g, rr in groups.items() if rr[0]["split"] == split)
        random.Random(f"DW1:FastDetector:42:{split}").shuffle(names)
        result.extend((g, split, groups[g]) for g in names[:160])
    write_set(sample, result)

table = stage / "neural-table.csv"
datasets = {"PASTED":sample, "Multilingual":data/"multilingual", "HTML_AI/data_v2":data/"html_legacy"}
if not (table.is_file() and table.with_suffix(".json").is_file()):
    detector = CachedDetector(stage / "fast-cache")
    build_meta_dataset(dataset_dir=list(datasets.values()), output_path=table, detector=detector,
                       perturbations=DEFAULT_PERTURBATIONS, seed=DEFAULT_SEED)
parts, meta = read_table(table)
val, test = parts["validation"], parts["test"]
labels = [row["target"] for row in val]
weights = [row["sample_weight"] for row in val]
calibration = calibrate([row["neural_discrepancy"] for row in val], labels, weights)
def logistic(rows, cal):
    return [sigmoid(cal["weight"]*row["neural_discrepancy"] + cal["bias"]) for row in rows]
def scores(rows, values, threshold):
    return dict(n=len(rows), groups=len({row["group_id"] for row in rows}),
                test=calculate_metrics(values, [r["target"] for r in rows], [r["sample_weight"] for r in rows], threshold))
report = dict(mask_model=DEFAULT_REF_MODEL, eval_model=DEFAULT_EVAL_MODEL, calibration=calibration,
              scope="Same frozen test table for all three variants", skipped_groups=meta.get("skipped_groups"),
              validation=calibration["validation_metrics"], **scores(test, logistic(test, calibration), calibration["threshold"]))
save_json(models / "fast_calibration.json", report)
save_json(reports / "fast_detector.json", report)
variants = {"FastDetector": (lambda rows: logistic(rows, calibration), calibration["threshold"])}

for name, neural in (("without_fast", False), ("with_fast", True)):
    root = stage / "catboost_variants" / name
    output = reports / f"catboost_{name}.json"
    if not output.is_file():
        train_model(table, root, output, stage/"logs"/name, 300, .2, neural)
    model = BoostingClassifier(root/"catboost_email_model.json",root/"catboost_calibration.json",root/"catboost_metadata.json")
    variants[name] = (lambda rows, classifier=model: boosting_probabilities(classifier, rows), model.calibration["threshold"])

groups_by_source = {name:{row["group_id"] for row in read_dataset(path)} for name,path in datasets.items()}
results = {}
for name, (infer, threshold) in variants.items():
    filters = {"all":test}
    filters.update({src:[row for row in test if row["group_id"] in groups] for src,groups in groups_by_source.items()})
    results[name] = {src: scores(rows, infer(rows), threshold) for src,rows in filters.items()
                     if {r["target"] for r in rows} == {0, 1}}
    print(name, [(src, row["n"], round(row["test"]["f1"],4), round(row["test"]["fpr"],4))
                 for src,row in results[name].items()], flush=True)
save_json(reports / "fast_catboost_common_benchmark.json", dict(table_identity=meta["table_sha256"],
                                                                first_class_test=results, skipped_groups=meta.get("skipped_groups")))
