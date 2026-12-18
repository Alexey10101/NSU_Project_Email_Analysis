"""
проверяет сохранённые модели и весь каталог кейса без повторного обучения.
метрики вычисляются только на размеченных выборках; в кейсе фиксируется покрытие.
"""

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from time import perf_counter

BASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE_DIR / "analysis"))

import boosting_analyze
import fragment_analyze
import html_analyze
import image_analyze
import text_analyze
from email_analyze import analyze_email_from_bytes, load_models
from mail_context import group_templates
from model_utils import calculate_metrics, read_dataset, save_json
from parser import EmailParser, clean_email_body
from text_analyze import sigmoid


def chart(labels, probabilities, path, weights=None):
    from sklearn.metrics import RocCurveDisplay
    import matplotlib.pyplot as plt
    RocCurveDisplay.from_predictions(labels, probabilities, sample_weight=weights)
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()


def boosting_probabilities(classifier, features):
    from catboost import Pool
    names = classifier.metadata["feature_names"]
    pool = Pool([classifier.vector(row) for row in features], feature_names=names)
    logits = classifier.model.predict(pool, prediction_type="RawFormulaVal", thread_count=2)
    cal = classifier.calibration
    return [sigmoid(cal["weight"] * float(score) + cal["bias"]) for score in logits]


def metrics_entry(name, probabilities, labels, weights, threshold, report_dir, scope, **details):
    result = dict(test=calculate_metrics(probabilities, labels, weights, threshold), threshold=threshold,
                  emails=len(labels), scope=scope, **details)
    chart(labels, probabilities, report_dir / f"{name}_roc.png", weights)
    return result


def evaluate_saved(args):
    reports = args.reports
    reports.mkdir(parents=True, exist_ok=True)
    result = {}
    test = [row for row in read_dataset(args.pasted) if row["split"] == "test"]
    parser = EmailParser()
    text_model = text_analyze.TextClassifier(json.loads((BASE_DIR / "models/text_classifier.json").read_text(encoding="utf-8")))
    base = boosting_analyze.BoostingClassifier()
    feature_rows, text_scores, labels, weights = [], [], [], []
    lexical = []
    for row in test:
        parsed = parser.parse_from_file(row["path"])
        lexical.append(fragment_analyze.analyze(parsed.text_plain or parsed.extracted_text_from_html))
        text = clean_email_body(parsed.text_plain or parsed.extracted_text_from_html)
        values = text_analyze.extract_all_features(text, include_score=False)
        feature_rows.append(boosting_analyze.extract_email_features(parsed, text_values=values))
        text_scores.append(text_model.probability(values))
        labels.append(row["target"])
        weights.append(row["weight"])
    result["text"] = metrics_entry("text", text_scores, labels, weights, .5, reports,
                                     "официальный test локального PASTED; точные группы старой текстовой модели не сохранены")
    probabilities = boosting_probabilities(base, feature_rows)
    result["catboost"] = metrics_entry("catboost", probabilities, labels, weights, base.calibration["threshold"], reports,
                                         "официальный test локального PASTED")
    scores = [row["ai_index"] if row else p for row, p in zip(lexical, probabilities)]
    limits = [row["threshold"] if row else base.calibration["threshold"] for row in lexical]
    decisions = [int(p >= t) for p, t in zip(scores, limits)]
    metrics = calculate_metrics(decisions, labels, weights)
    ranking = calculate_metrics(scores, labels, weights)
    metrics.update(roc_auc=ranking["roc_auc"], brier=ranking["brier"])
    result["overall"] = dict(test=metrics, emails=len(labels), paragraphs=sum(bool(row) for row in lexical),
                             fallback=lexical.count(None), scope="PASTED без изображений, порог каждой модели свой")
    chart(labels, scores, reports / "overall_roc.png", weights)
    print(f"PASTED: проверено {len(labels)} писем", flush=True)
    if args.neural_table.is_file():
        from train_boosting import read_table
        parts, meta = read_table(args.neural_table)
        rows = parts["test"]
        labels, weights = [row["target"] for row in rows], [row["sample_weight"] for row in rows]
        for name in ("comparison", "neural"):
            folder = BASE_DIR / "models" / name
            model = boosting_analyze.BoostingClassifier(folder / "catboost_email_model.json",
                                                       folder / "catboost_calibration.json", folder / "catboost_metadata.json")
            if model.metadata["table_sha256"] != meta["table_sha256"]:
                result[name] = dict(status="different_table")
                continue
            probabilities = boosting_probabilities(model, rows)
            result[name] = metrics_entry(name, probabilities, labels, weights, model.calibration["threshold"], reports,
                                         "test из сохранённой таблицы FastDetector", table_sha256=meta["table_sha256"])
        fast = json.loads((BASE_DIR / "training/reports/neural_fast.json").read_text(encoding="utf-8"))
        cal = fast["calibration"]
        if (meta.get("neural", {}).get("mask_model"), meta.get("neural", {}).get("eval_model")) == (fast["mask_model"], fast["eval_model"]):
            scores = [sigmoid(cal["weight"] * row["neural_discrepancy"] + cal["bias"]) for row in rows]
            result["fast_cached"] = metrics_entry("fast_cached", scores, labels, weights, cal["threshold"], reports,
                                                  "сохранённые реальные признаки FastDetector, без нового расчёта Qwen")
    image = image_analyze.load_classifier()
    if image is not None and args.images.is_dir():
        parts, removed, digest = image_analyze.read_dataset(args.images)
        values, labels = zip(*parts["test"])
        cal = image.model["calibration"]
        probabilities = [sigmoid(cal["weight"] * image.decision(row) + cal["bias"]) for row in values]
        result["image"] = metrics_entry("image", probabilities, list(labels), None, cal["threshold"], reports,
                                         "Tiny-GenImage, сохранённый локальный набор", annotations_sha256=digest, duplicates_removed=removed)
    fast_report = BASE_DIR / "training/reports/neural_fast.json"
    if fast_report.is_file():
        fast = json.loads(fast_report.read_text(encoding="utf-8"))
        result["fast_previous"] = dict(test=fast["test"], threshold=fast["calibration"]["threshold"],
                                       emails=fast["coverage"]["test"]["emails_scored"], scope="сохранённая проверка FastDetector на PASTED")
    result["html"] = dict(status="not_trained")
    if html_analyze.MODEL_PATH.is_file() and html_analyze.CALIBRATION_PATH.is_file() and args.html.is_dir():
        model = html_analyze.HtmlClassifier(json.loads(html_analyze.MODEL_PATH.read_text(encoding="utf-8")),
                                            json.loads(html_analyze.CALIBRATION_PATH.read_text(encoding="utf-8")))
        rows = [row for row in read_dataset(args.html) if row["split"] == "test"]
        probabilities = []
        for row in rows:
            parsed = parser.parse_from_file(row["path"])
            probabilities.append(model.probability(html_analyze.extract_all_features(parsed.text_html, parsed.headers, parsed.text_plain)))
        result["html"] = metrics_entry("html", probabilities, [row["target"] for row in rows], [row["weight"] for row in rows],
                                        model.calibration["threshold"], reports, "парный HTML test")
    if (reports / "characters.json").is_file():
        pilot = json.loads((reports / "characters.json").read_text(encoding="utf-8"))
        result["characters"] = dict(test=pilot["test"], threshold=pilot["threshold"], emails=pilot["counts"]["test"],
                                    scope=pilot["scope"], annotations_sha256=pilot["annotations_sha256"])
    for name in ("multilingual", "spans", "image_net", "fusion"):
        report = BASE_DIR / "training/reports" / f"{name}_metrics.json"
        result[name] = json.loads(report.read_text(encoding="utf-8")) if report.is_file() else dict(status="not_trained")
    save_json(reports / "saved_models.json", result)
    write_summary(result, reports / "saved_models.md")
    return result


def write_summary(result, path):
    lines = ["# Сохранённые модели", "", "Повторная проверка без переобучения.", "",
             "| модель | тест | F1 | ROC-AUC | FPR |", "|---|---:|---:|---:|---:|"]
    for name, row in result.items():
        values = row.get("test")
        if values and isinstance(values, dict) and "f1" in values:
            count = row.get("emails", row.get("counts", {}).get("test", "—"))
            auc = f'{values["roc_auc"]:.3f}' if values["roc_auc"] is not None else "—"
            lines.append(f'| {name} | {count} | {values["f1"]:.3f} | {auc} | {values["fpr"]:.3f} |')
        else:
            lines.append(f'| {name} | {row.get("status", "нет метрик")} | — | — | — |')
    lines.extend(["", "Цели ТЗ: F1 ≥ 0,70, ROC-AUC ≥ 0,70 и FPR ≤ 0,20.",
                  "В кейсе куратора 1 850 писем по одному заданию. Для оценки ложных тревог нужна отдельная контрольная группа.",
                  "Результаты разных тестовых выборок нельзя напрямую сравнивать.",
                  "Символьный классификатор characters проверен на 23 парах из шести языковых рассылок.",
                  "Подробности по языкам в [отчёте](characters.json). Строка multilingual относится к отдельной XLM-R."])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def evaluate_case(source, output, reports):
    source, output, reports = Path(source), Path(output), Path(reports)
    emails = sorted(source.rglob("*.eml"))
    if not emails:
        raise ValueError("не найдено писем кейса")
    image, boosting = load_models()
    begun = perf_counter()
    counters, by_folder, errors, records = Counter(), {}, [], []
    languages, templates = Counter(), {}
    char_counts = defaultdict(Counter)
    for index, path in enumerate(emails, 1):
        name = path.relative_to(source).as_posix()
        folder = by_folder.setdefault(path.parent.name, Counter())
        folder["total"] += 1
        try:
            result = analyze_email_from_bytes(path.read_bytes(), image_model=image, boosting_model=boosting)
            result["file"] = name
            lang = result["language"]
            languages[lang] += 1
            if result.get("characters"):
                score = result["characters"]
                char_counts[lang]["scored"] += 1
                char_counts[lang]["flagged"] += score["ai_index"] >= score["threshold"]
            templates.setdefault(path.parent.name, Counter())[result["template_id"]] += 1
            folder["analyzed"] += 1
            folder["flagged"] += result["overall"]["verdict"] not in (None, "Human-Written")
            folder["paragraphs"] += "paragraphs" in result
            counters["analyzed"] += 1
            counters["has_html"] += bool(result["html"]["has_html"])
            counters["has_images"] += bool(result["images"]["counts"]["total"])
            counters["scored"] += result["overall"]["ai_index"] is not None
            folder["scored"] += result["overall"]["ai_index"] is not None
        except (OSError, ValueError, RuntimeError, TypeError, KeyError, RecursionError) as error:
            result = dict(file=name, status="parse_error", error=str(error))
            errors.append(dict(file=name, type=type(error).__name__))
            folder["errors"] += 1
        save_json(output / Path(name).with_suffix(".json"), result)
        records.append(dict(file=name, status=result.get("status", "ok"), overall=result.get("overall"),
                            language=result.get("language", "und"), layout_id=result.get("layout_id"),
                            template_id=result.get("template_id")))
        if index % 100 == 0:
            print(f"кейс: {index}/{len(emails)}", flush=True)
    group_templates(records)
    layouts = {row["layout_id"] for row in records if row.get("layout_count", 0) > 1}
    mixed = {row["layout_id"] for row in records if len(row.get("layout_languages", [])) > 1}
    elapsed = perf_counter() - begun
    for folder, counts in templates.items():
        counts.pop(None, None)
        by_folder[folder]["templates"] = len(counts)
        by_folder[folder]["repeated_layout"] = sum(n for n in counts.values() if n > 1)
    summary = dict(total=len(emails), errors=len(errors), languages=dict(languages.most_common()), **counters,
                   characters=dict(char_counts), repeated_layout_groups=len(layouts), cross_language_groups=len(mixed),
                   emails_in_repeated_layouts=sum(row["layout_id"] in layouts for row in records),
                  folders={name: dict(values) for name, values in by_folder.items()}, seconds=round(elapsed, 3),
                  seconds_per_email=round(elapsed / len(emails), 6),
                  note="samples_prompt содержит сгенерированные письма одного задания. Остальные папки не образуют контрольную выборку. Язык определён автоматически.")
    save_json(output / "summary.json", dict(summary=summary, errors=errors, records=records))
    save_json(reports / "case_coverage.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--case", type=Path)
    cli.add_argument("--case-output", type=Path, default=BASE_DIR / "training/data/case_reports")
    cli.add_argument("--pasted", type=Path, default=BASE_DIR / "datasets/PASTED/data")
    cli.add_argument("--images", type=Path, default=BASE_DIR / "datasets/GenImage/data")
    cli.add_argument("--html", type=Path, default=html_analyze.DATASET_PATH)
    cli.add_argument("--neural-table", type=Path, default=BASE_DIR / "training/data/neural_table.csv")
    cli.add_argument("--reports", type=Path, default=BASE_DIR / "training/reports/check")
    args = cli.parse_args()
    if args.case:
        evaluate_case(args.case, args.case_output, args.reports)
    else:
        evaluate_saved(args)
