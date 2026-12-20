from pathlib import Path
import json
import sys
repo, stage, data, models, reports, image_base = map(Path, sys.argv[1:])
sys.path[:0] = [str(repo / folder) for folder in ("analysis", "training")]
from boosting_analyze import BoostingClassifier
from evaluate_project import boosting_probabilities
from fragment_analyze import analyze
from learned_analyze import span_labels
from model_utils import calculate_metrics, read_dataset, save_json
from parser import EmailParser, clean_email_body
from text_analyze import TextClassifier, extract_all_features
from train_boosting import read_table

reference = repo / "models"
parts, table = read_table(stage / "features.csv")
results = {}
sources = {"PASTED": data/"pasted", "Multilingual": data/"multilingual", "HTML_AI/data_v2":data/"html_legacy"}
parser = EmailParser()
for name, path in sources.items():
    samples = [row for row in read_dataset(path) if row["split"] == "test"]
    groups = {r["group_id"] for r in samples}
    features = [row for row in parts["test"] if row["group_id"] in groups]
    if len(samples) != len(features):
        raise ValueError(f"{name}: common test coverage differs")
    text_features, lexical_cases = [], []
    for row in samples:
        parsed = parser.parse_from_file(row["path"])
        text = parsed.text_plain or parsed.extracted_text_from_html
        text_features.append(extract_all_features(clean_email_body(text), include_score=False))
        lexical_cases.append((text,row))
    labels, weights = [r["target"] for r in samples], [r["weight"] for r in samples]
    y, w = [r["target"] for r in features], [r["sample_weight"] for r in features]
    compared = {}
    for version, root in (("baseline",reference),("stage2",models)):
        cat = BoostingClassifier(root/"catboost_email_model.json",root/"catboost_calibration.json",root/"catboost_metadata.json")
        cat_metrics = calculate_metrics(boosting_probabilities(cat,features),y,w,cat.calibration["threshold"])
        style = TextClassifier(json.loads((root/"text_classifier.json").read_text(encoding="utf-8")))
        style_metrics = calculate_metrics([style.probability(row) for row in text_features],labels,weights)
        compared[version] = dict(catboost=cat_metrics,text_style=style_metrics)
        if name == "PASTED":
            logits, py, pw = [], [], []
            tp = fp = fn = 0
            limit = None
            for text,row in lexical_cases:
                out = analyze(text,root/"paragraphs.json",lang="en")
                if out is None:
                    continue
                logits.append(out["ai_index"])
                py.append(row["target"])
                pw.append(row["weight"])
                limit = out["threshold"]
                gold = [[span["start"],span["end"]] for span in row["annotation"].get("generated_spans",[]) if span["zone"]=="body"]
                marked = [[zone["start"],zone["end"]] for zone in out["zones"] if zone["zone"]=="paragraph" and zone["ai_index"]>=zone["threshold"]]
                if row["target"] and not gold:
                    continue
                for truth,predicted in zip(span_labels(len(text),gold),span_labels(len(text),marked)):
                    tp += bool(truth and predicted)
                    fp += bool(predicted and not truth)
                    fn += bool(truth and not predicted)
            if set(py) == {0,1}:
                compared[version]["paragraphs"] = dict(scored=len(py), char_f1=2*tp/(2*tp+fp+fn),
                                                          **calculate_metrics(logits,py,pw,limit))
    results[name] = dict(test=len(samples),groups=len(groups),variants=compared)
    print(name,len(samples),[(version,round(models["catboost"]["f1"],4),round(models["text_style"]["f1"],4))
                            for version,models in compared.items()],flush=True)

current_image=json.loads((reports/"image.json").read_text(encoding="utf-8"))
baseline_image=json.loads((repo/"training/reports/rtx3060-baseline/image_net_metrics.json").read_text(encoding="utf-8"))
assert current_image["counts"] == baseline_image["counts"]
save_json(reports/"classic_common_benchmark.json",dict(table_sha256=table["table_sha256"], datasets=results,
    image=dict(dataset="Tiny-GenImage",test=current_image["counts"]["test"],
               annotations_sha256=current_image["dataset_annotations_sha256"],
               classic=current_image["test"],resnet18=baseline_image["test"]),
    note="Legacy text-style model has no stored training-group list"))
