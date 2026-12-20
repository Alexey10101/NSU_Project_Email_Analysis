from collections import defaultdict
from email import policy
from email.parser import BytesParser
from html import escape
from pathlib import Path
import json
import random
import shutil
import sys

repo, stage, data, models, reports, reference = map(Path, sys.argv[1:])
sys.path[:0] = [str(repo / folder) for folder in ("analysis", "scripts")]
from html_analyze import HtmlClassifier, extract_all_features, train_classifier
from model_utils import calculate_metrics, read_dataset, save_json
from parser import EmailParser
from prepare_fusion_data import write_set

splits = ("train", "validation", "test")
caps = {"train": 300, "validation": 80, "test": 100}
templates = {
    "train": ("<main>{body}</main>", "<section><div>{body}</div></section>", "<table><tr><td>{body}</td></tr></table>"),
    "validation": ("<article><div>{body}</div></article>", "<div><blockquote>{body}</blockquote></div>"),
    "test": ("<section><article>{body}</article></section>", "<table><tbody><tr><td><div>{body}</div></td></tr></tbody></table>"),
}
parser = EmailParser()
historical = data / "html_legacy"
mixed = data / "html_mixed"
rendered = data / "html_pasted_rendered"


def by_group(location):
    groups = defaultdict(list)
    for row in read_dataset(location):
        groups[row["group_id"]].append(row)
    return [(g, rr[0]["split"], rr) for g, rr in groups.items()]


if not (rendered / "manifest.json").is_file():
    pasted = by_group(data / "pasted")
    selected = []
    for split in splits:
        records = sorted((entry for entry in pasted if entry[1] == split), key=lambda entry: entry[0])
        random.Random(f"DW1:HTML:42:{split}").shuffle(records)
        selected.extend(records[:caps[split]])
    paths = stage / "html-render-work"
    paths.mkdir(exist_ok=True)
    converted = []
    for index, (group, split, rows) in enumerate(selected):
        family = templates[split][index % len(templates[split])]
        current = []
        for j, row in enumerate(rows):
            raw = row["path"].read_bytes()
            parsed = parser.parse_from_bytes(raw)
            body = parsed.text_plain
            if not body.strip():
                raise ValueError(f"Missing body: {group}")
            html = "".join("<p>" + escape(p).replace("\n", "<br>") + "</p>" for p in body.split("\n\n"))
            html = "<!doctype html><html><body>" + family.format(body=html) + "</body></html>"
            message = BytesParser(policy=policy.default).parsebytes(raw)
            message.clear_content()
            message.set_content(body)
            message.add_alternative(html, subtype="html")
            path = paths / f"{index:05d}-{j}.eml"
            path.write_bytes(message.as_bytes(policy=policy.SMTP))
            current.append(dict(row, path=path, annotation=dict(row["annotation"], domain="PAS­TED rendered HTML",
                                                               provenance="paired text from PASTED; fixed layout within group")))
        converted.append((group, split, current))
    write_set(rendered, converted)
    save_json(reports / "html_render_manifest.json", dict(groups=caps, same_template_within_pair=True,
                    independent_template_families=True, source="PASTED pre-existing human/edited pairs", synthetic_layout=True))
if not (mixed / "manifest.json").is_file():
    write_set(mixed, by_group(historical) + by_group(rendered))


def load(root):
    def get(name):
        return json.loads((root / name).read_text(encoding="utf-8"))
    return HtmlClassifier(get("html_classifier.json"), get("html_calibration.json"))


def evaluate(classifier, location, split):
    rows = [row for row in read_dataset(location) if row["split"] == split]
    probabilities = []
    for row in rows:
        parsed = parser.parse_from_file(row["path"])
        probabilities.append(classifier.probability(extract_all_features(parsed.text_html, parsed.headers, parsed.text_plain)))
    return dict(n=len(rows), groups=len({r["group_id"] for r in rows}),
                test=calculate_metrics(probabilities, [r["target"] for r in rows], [r["weight"] for r in rows], classifier.calibration["threshold"]))


variants = {"baseline": reference}
for name, dataset in (("historical", historical), ("mixed", mixed)):
    root = stage / "html-variants" / name
    root.mkdir(parents=True, exist_ok=True)
    report = reports / f"html_{name}_fit.json"
    if not report.is_file():
        train_classifier(dataset, root / "html_classifier.json", root / "html_calibration.json", report)
    variants[name] = root
result = {}
for name, root in variants.items():
    classifier = load(root)
    result[name] = {
        "historical_test": evaluate(classifier, historical, "test"),
        "pasted_rendered_test": evaluate(classifier, rendered, "test"),
    }
    if name != "baseline":
        result[name]["historical_validation"] = evaluate(classifier, historical, "validation")
eligible = ("historical", "mixed")
def rank(name):
    value = result[name]["historical_validation"]["test"]
    return (value["fpr"] <= .20, value["f1"], value["roc_auc"], -value["fpr"])
selected = max(eligible, key=rank)
for filename in ("html_classifier.json", "html_calibration.json"):
    shutil.copyfile(variants[selected] / filename, models / filename)
save_json(reports / "html_common_benchmark.json", dict(selected=selected, selection="historical validation only", variants=result))
for name, values in result.items():
    print(name, [(key, val["groups"], round(val["test"]["f1"],4), round(val["test"]["roc_auc"],4), round(val["test"]["fpr"],4))
                 for key, val in values.items()], flush=True)
print("Selected HTML candidate:", selected, flush=True)
