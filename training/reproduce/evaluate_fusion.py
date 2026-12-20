from pathlib import Path
import math
import sys

repo, stage, data, models, reports, baseline = map(Path, sys.argv[1:])
sys.path[:0] = [str(repo / folder) for folder in ("analysis", "training")]
from catboost import CatBoostClassifier, Pool
from email_analyze import analyze_email_from_bytes, load_models
from fusion_analyze import BLOCKS, FEATURES, vector
from model_utils import calibrate, calculate_metrics, read_dataset, save_json
from text_analyze import sigmoid
from train_fusion import build_rows

dataset = data / "fusion"
parts = build_rows(dataset, models, stage / "fusion-cache")
truth = [r for r in read_dataset(dataset) if r["split"] == "test"]
assert [row["target"] for row in truth] == [label for _,label,_ in parts["test"]]
known = {
    "Multilingual": {row["group_id"] for row in read_dataset(repo/"datasets/Multilingual/data")},
    "HTML_AI/data_v2": {row["group_id"] for row in read_dataset(repo/"datasets/HTML_AI/data_v2")},
}
scopes = {"all":list(range(len(truth)))}
scopes.update({name:[i for i,row in enumerate(truth) if row["group_id"] in groups] for name,groups in known.items()})
labels = [row["target"] for row in truth]
weights = [row["weight"] for row in truth]


def metrics(probabilities, threshold):
    result = {}
    for name, ix in scopes.items():
        valid = [i for i in ix if probabilities[i] is not None]
        if {labels[i] for i in valid} != {0, 1}:
            result[name] = dict(n=len(ix), scored=len(valid), status="insufficient_labels_or_scores")
            continue
        result[name] = dict(n=len(ix), scored=len(valid), groups=len({truth[i]["group_id"] for i in valid}),
                            **calculate_metrics([probabilities[i] for i in valid], [labels[i] for i in valid],
                                                [weights[i] for i in valid], threshold))
    return result


ablations = {}
for disabled in (None, *BLOCKS):
    def pool(split):
        rows = parts[split]
        return Pool([vector(dict(values, **{disabled: None}) if disabled else values) for values, _, _ in rows],
                    label=[value for _, value, _ in rows], weight=[value for _, _, value in rows],
                    feature_names=list(FEATURES))
    model = CatBoostClassifier(iterations=300, depth=4, learning_rate=.05, thread_count=2, random_seed=42,
                               verbose=False, allow_writing_files=False)
    model.fit(pool("train"))
    v = [float(logit) for logit in model.predict(pool("validation"), prediction_type="RawFormulaVal")]
    validation = parts["validation"]
    cal = calibrate(v, [label for _,label,_ in validation], [w for _,_,w in validation])
    raws = model.predict(pool("test"), prediction_type="RawFormulaVal")
    probabilities = [sigmoid(cal["weight"] * float(logit) + cal["bias"]) for logit in raws]
    name = "all_blocks" if disabled is None else f"without_{disabled}"
    value = metrics(probabilities, cal["threshold"])
    ablations[name] = value
    print(name, [(tag, round(m.get("f1",0),4), round(m.get("fpr",0),4)) for tag,m in value.items()], flush=True)

legacy_images, legacy_boosting = load_models(baseline)
decisions, probabilities = [], []
for row in truth:
    old = analyze_email_from_bytes(row["path"].read_bytes(), legacy_images, legacy_boosting, model_root=baseline)
    overall = old["overall"]
    p = overall.get("ai_index")
    limit = overall.get("threshold")
    probabilities.append(p)
    decisions.append(float(p >= limit) if p is not None and limit is not None else None)
old_metrics = metrics(decisions,.5)
for src, ix in scopes.items():
    valid = [i for i in ix if probabilities[i] is not None and decisions[i] is not None]
    if {labels[i] for i in valid} == {0,1}:
        old_metrics[src]["roc_auc"] = calculate_metrics([probabilities[i] for i in valid], [labels[i] for i in valid],
                                                     [weights[i] for i in valid])["roc_auc"]
coverage = {split: {block: sum(row[0][block] is not None for row in rows) for block in BLOCKS}
            for split,rows in parts.items()}
save_json(reports / "fusion_common_benchmark.json", dict(legacy=old_metrics, ablations=ablations,
    coverage=coverage, scope="pilot multichannel benchmark with reserved groups and synthetic Tiny-GenImage attachments"))
