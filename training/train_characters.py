"""обучение символьной модели и сравнение с базовыми оценками на парных письмах."""

import argparse
import hashlib
import sys
from collections import Counter, defaultdict
from pathlib import Path
from itertools import product

BASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE_DIR / "analysis"))

from char_analyze import MODEL_PATH, clean_text, features, probability
from email_analyze import analyze_email_from_bytes, load_models
from mail_context import language
from model_utils import calculate_metrics, read_dataset, save_json
from parser import EmailParser


def examples(directory):
    parts = defaultdict(list)
    groups, seen = defaultdict(list), {}
    parser = EmailParser()
    for row in read_dataset(directory):
        raw = parser.parse_from_file(row["path"]).text_plain
        text = clean_text(raw)
        lang = row["annotation"]["language"]
        if len(text) < 30 or language(text) != lang:
            raise ValueError(f"проверь язык и кодировку {row['filename']}")
        if seen.setdefault(text.casefold(), row["group_id"]) != row["group_id"]:
            raise ValueError("один текст попал в разные группы")
        row.update(text=text, raw=raw, lang=lang)
        groups[row["group_id"]].append(row)
        parts[row["split"]].append(row)
    for pair in groups.values():
        if len(pair) != 2 or pair[0]["lang"] != pair[1]["lang"] or pair[0]["text"].casefold() == pair[1]["text"].casefold():
            raise ValueError("нужны пары с разными текстами на одном языке")
    return parts


def fit(rows, mode):
    from sklearn.feature_extraction import DictVectorizer
    from sklearn.linear_model import LogisticRegression
    from threadpoolctl import threadpool_limits

    # редкие сочетания не переносим в модель
    values = [features(row["text"], mode) for row in rows]
    freq = Counter(term for vector in values for term in vector)
    vectorizer = DictVectorizer()
    matrix = vectorizer.fit_transform({k: v for k, v in vector.items() if freq[k] >= 4} for vector in values)
    classifier = LogisticRegression(C=20, max_iter=500, random_state=42)
    with threadpool_limits(limits=2):
        classifier.fit(matrix, [row["target"] for row in rows])
    weights = dict(zip(vectorizer.feature_names_, classifier.coef_[0].round(9).tolist()))
    return dict(mode=mode, languages=sorted({row["lang"] for row in rows}), weights=weights,
                bias=float(classifier.intercept_[0]))


def changed_lines(rows):
    # сравниваем оригинал с правкой только в обучающей части
    pairs = defaultdict(list)
    for row in rows:
        pairs[row["group_id"]].append(row)
    result = []
    for left, right in pairs.values():
        for row, other in ((left, right), (right, left)):
            for line in row["raw"].splitlines():
                value = clean_text(line)
                if len(value) >= 15 and line.strip() not in other["raw"]:
                    result.append(dict(row, text=value))
    return result


def select_model(parts):
    candidates = []
    labels = [r["target"] for r in parts["validation"]]
    lines = changed_lines(parts["train"])
    for scope, mode in product(("full", "lines"), ("letters", "shape", "both")):
        rows = lines if scope == "lines" else parts["train"]
        if len({r["target"] for r in rows}) < 2:
            continue
        model = dict(fit(rows, mode), scope=scope)
        scores = [probability(r["raw"], model) for r in parts["validation"]]
        for threshold in [1., *sorted(set(scores))]:
            stats = calculate_metrics(scores, labels, threshold=threshold)
            if stats["fpr"] <= .2:
                candidates.append((stats, threshold, model))
    stats, threshold, model = max(candidates, key=lambda x: (x[0]["f1"], x[0]["roc_auc"], -x[0]["fpr"]))
    model["threshold"] = threshold
    return model, stats


def evaluate(rows, model):
    images, boosting = load_models()
    for row in rows:
        result = analyze_email_from_bytes(row["path"].read_bytes(), images, boosting)
        row["catboost"] = result["catboost"]["ai_index"]
        row["overall"] = result["overall"]["ai_index"]
        row["limit"] = result["overall"]["threshold"]
        row["characters"] = probability(row["raw"], model)
    summary = {}
    for lang in ["all", *model["languages"]]:
        subset = [r for r in rows if lang == "all" or r["lang"] == lang]
        if not subset:
            continue
        labels = [r["target"] for r in subset]
        pairs = defaultdict(dict)
        for row in subset:
            pairs[row["group_id"]][row["target"]] = row["characters"] >= model["threshold"]
        summary[lang] = dict(emails=len(labels), pairs=len(pairs),
                             same_verdict=sum(p[0] == p[1] for p in pairs.values()),
                             correct_pairs=sum(not p[0] and p[1] for p in pairs.values()))
        for key, limit in (("characters", model["threshold"]), ("catboost", boosting.calibration["threshold"]), ("overall", None)):
            if any(r[key] is None for r in subset):
                raise ValueError(f"нет оценки {key} в выборке {lang}")
            scores = [r[key] for r in subset]
            if limit is None:
                flags = [int(r[key] >= r["limit"]) for r in subset]
                values = calculate_metrics(flags, labels)
                ranking = calculate_metrics(scores, labels)
                values.update(roc_auc=ranking["roc_auc"], brier=ranking["brier"])
            else:
                values = calculate_metrics(scores, labels, threshold=limit)
            summary[lang][key] = values
    return summary


def train(dataset, path, report):
    parts = examples(dataset)
    model, validation = select_model(parts)
    model["annotations_sha256"] = hashlib.sha256((dataset / "annotations.jsonl").read_bytes()).hexdigest()
    results = evaluate(parts["test"], model)
    save_json(path, model)
    save_json(report, dict(mode=model["mode"], unit=model["scope"], threshold=model["threshold"], annotations_sha256=model["annotations_sha256"],
                           counts={name: len(rows) for name, rows in parts.items()}, validation=validation,
                           test=results["all"]["characters"], by_language=results,
                           scope="Пилотная проверка на исторических рассылках. Символьная оценка не влияет на вердикт."))
    print(model["mode"], validation, flush=True)
    for lang, values in results.items():
        print(lang, values["emails"], {key: round(values[key]["f1"], 3) for key in ("characters", "catboost", "overall")})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--dataset", type=Path, default=BASE_DIR / "datasets/Multilingual/data")
    cli.add_argument("--model", type=Path, default=MODEL_PATH)
    cli.add_argument("--report", type=Path, default=BASE_DIR / "training/reports/check/characters.json")
    args = cli.parse_args()
    train(args.dataset, args.model, args.report)
