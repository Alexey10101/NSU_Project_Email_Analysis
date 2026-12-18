"""обучение на абзацах PASTED. границы правок нужны только при обучении и проверке."""

import argparse
import hashlib
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE_DIR / "analysis"))

from fragment_analyze import MODEL_PATH, SENTENCE, decision, paragraphs, probability, terms
from learned_analyze import span_labels
from model_utils import calculate_metrics, calibrate, read_dataset, save_json
from parser import EmailParser


def examples(directory):
    parser = EmailParser()
    parts = {"train": [], "validation": [], "test": []}
    for row in read_dataset(directory):
        text = parser.parse_from_file(row["path"]).text_plain.replace("\r\n", "\n")
        spans = [(s["start"], s["end"]) for s in row["annotation"]["generated_spans"] if s["zone"] == "body"]
        if bool(spans) != bool(row["target"]) or any(not 0 <= a < b <= len(text) for a, b in spans):
            raise ValueError(f"неверная разметка {row['filename']}")
        parts[row["split"]].append((text, spans))
    return parts


def labeled(text, spans, sentences=False):
    intervals = (m.span() for m in SENTENCE.finditer(text) if len(m.group().split()) >= 4) if sentences else paragraphs(text)
    for start, end in intervals:
        overlap = sum(max(0, min(end, b) - max(start, a)) for a, b in spans)
        yield start, end, int(overlap * 2 >= end - start)


def fit(rows):
    from sklearn.feature_extraction.text import CountVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import normalize
    from threadpoolctl import threadpool_limits
    import numpy as np

    # одинаковые неизменённые абзацы пары участвуют в обучении один раз
    unique = {}
    for text, spans in rows:
        for a, b, label in labeled(text, spans):
            value = text[a:b]
            if len(value.split()) >= 4:
                unique.setdefault(value, set()).add(label)
    items = [(value, next(iter(labels))) for value, labels in unique.items() if len(labels) == 1]
    vectorizer = CountVectorizer(analyzer=terms, min_df=12, max_features=40000, dtype=np.float64)
    matrix = vectorizer.fit_transform(value for value, _ in items)
    matrix.data = 1 + np.log(matrix.data)
    matrix = normalize(matrix)
    classifier = LogisticRegression(C=8, max_iter=300, class_weight="balanced", random_state=42)
    with threadpool_limits(limits=2):
        classifier.fit(matrix, [label for _, label in items])
    weights = {str(name): round(float(w), 8) for name, w in zip(vectorizer.get_feature_names_out(), classifier.coef_[0])}
    return dict(weights=weights, bias=float(classifier.intercept_[0]), paragraphs_train=len(items))


def collect(rows, model):
    scores = {name: ([], []) for name in ("document", "paragraph", "sentence")}
    for text, spans in rows:
        values = []
        for name in ("paragraph", "sentence"):
            for a, b, label in labeled(text, spans, name == "sentence"):
                score = decision(text[a:b], model)
                scores[name][0].append(score)
                scores[name][1].append(label)
                if name == "paragraph":
                    values.append(score)
        scores["document"][0].append(max(values))
        scores["document"][1].append(int(bool(spans)))
    return scores


def localization(rows, model):
    tp = fp = fn = 0
    for text, spans in rows:
        expected = span_labels(len(text), spans)
        for a, b in paragraphs(text):
            predicted = probability(decision(text[a:b], model), model["paragraph"]) >= model["paragraph"]["threshold"]
            edited = sum(expected[a:b])
            if predicted:
                tp += edited
                fp += b - a - edited
        fn += sum(expected)
    fn -= tp
    return dict(char_f1=2 * tp / max(1, 2 * tp + fp + fn), tp=tp, fp=fp, fn=fn)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--dataset", type=Path, default=BASE_DIR / "datasets/PASTED/data")
    cli.add_argument("--model", type=Path, default=MODEL_PATH)
    cli.add_argument("--reports", type=Path, default=BASE_DIR / "training/reports/check")
    args = cli.parse_args()
    parts = examples(args.dataset)
    print("обучение на абзацах", flush=True)
    model = fit(parts["train"])
    model["dataset_sha256"] = hashlib.sha256((args.dataset / "annotations.jsonl").read_bytes()).hexdigest()
    for name, (scores, labels) in collect(parts["validation"], model).items():
        model[name] = calibrate(scores, labels, [1.] * len(scores), .17)
        print(name, model[name]["validation_metrics"], flush=True)
    save_json(args.model, model)
    report = dict(counts={name: len(rows) for name, rows in parts.items()}, dataset_sha256=model["dataset_sha256"],
                  settings=dict(C=8, min_df=12, max_features=40000, seed=42, max_validation_fpr=.17),
                  localization=localization(parts["test"], model))
    args.reports.mkdir(exist_ok=True, parents=True)
    for name, (scores, labels) in collect(parts["test"], model).items():
        cal = model[name]
        probabilities = [probability(score, cal) for score in scores]
        report[name] = dict(test=calculate_metrics(probabilities, labels, threshold=cal["threshold"]),
                            count=len(scores), threshold=cal["threshold"], validation=cal["validation_metrics"])
        if name == "document":
            from evaluate_project import chart
            chart(labels, probabilities, args.reports / "paragraphs_roc.png")
    save_json(args.reports / "paragraphs.json", report)
    print(report["document"], report["localization"])


if __name__ == "__main__":
    main()
