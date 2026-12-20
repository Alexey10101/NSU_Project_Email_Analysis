"""сбор метрик моделей DW-1 из сохранённых отчётов об обучении и проверке."""

import argparse
import csv
import io
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
LEGACY = "legacy"
BASELINE = "rtx3060-baseline"
SMOKE = BASELINE + "/smoke"
STAGE = "rtx3060-stage2"
PASTED = "PASTED"
MAIL = "Multilingual"
HTML = "HTML_AI/data_v2"
RENDERED = "PASTED/rendered-html"
IMAGES = "Tiny-GenImage"
FUSION_DATA = "Fusion (held-out mail and attached images)"
CLASSIFICATION = "LLMTrace Classification"
LOCALIZATION = "LLMTrace Detection"
MIXED_MAIL = "PASTED + Multilingual + HTML_AI/data_v2"
HTML_MIX = "HTML_AI/data_v2 + PASTED/rendered-html"

NAMES = {
    "text-style": "Текстовые признаки",
    "paragraphs": "Модель абзацев",
    "characters": "Символьная модель",
    "catboost": "CatBoost по признакам",
    "html": "HTML-классификатор",
    "image-classic": "Классический детектор изображений",
    "resnet18": "ResNet18",
    "xlmr-classification": "XLM-R для классификации",
    "xlmr-localization": "XLM-R для локализации",
    "fastdetector": "FastDetector",
    "overall-rules": "Правила итоговой оценки",
    "fusion-catboost": "Итоговый CatBoost",
    "mail-policy": "Сводная оценка письма по типам правок",
}
SCORES = ("precision", "recall", "f1", "roc_auc", "fpr", "accuracy", "brier", "confusion")


def pointer(*parts):
    return "".join("/" + str(part).replace("~", "~0").replace("/", "~1") for part in parts)


def metrics(values):
    return {key: values[key] for key in SCORES if key in values}


def size(value):
    if isinstance(value, int):
        return {"samples": value}
    return {key: val for key, val in {
        "samples": value.get("emails", value.get("emails_scored")),
        "groups": value.get("groups", value.get("groups_selected")),
    }.items() if val is not None}


class Catalog:
    def __init__(self, root):
        self.root = root
        self.runs = {}
        self.cache = {}

    def read(self, source):
        if source not in self.cache:
            path = self.root / "training" / "reports" / source
            if not path.is_file():
                raise FileNotFoundError(f"Исходный отчёт отсутствует: {path}")
            self.cache[source] = json.loads(path.read_text(encoding="utf-8-sig"))
        return self.cache[source]

    def run(self, model, key, training, unit="email", **details):
        identity = (model, key)
        if identity in self.runs:
            raise ValueError(f"Повторный идентификатор прогона: {identity}")
        self.runs[identity] = dict(id=key, training_datasets=training, unit=unit,
                                   **details, evaluations=[])
        return identity

    def add(self, identity, dataset, cohort, source, selector, values, *,
            split="test", n=None, groups=None, unit=None, calibration=None,
            language=None, threshold=None, localization=None, input_fingerprint=None):
        one_class = ((cohort == "negative-controls" and "fpr" in values)
                     or (cohort == "positive-controls" and "recall" in values))
        if "f1" not in values and not one_class:
            raise ValueError(f"Оценка F1 отсутствует: {source}{pointer(*selector)}")
        run = self.runs[identity]
        item = dict(dataset=dataset, cohort=cohort, split=split, unit=unit or run["unit"],
                    n=n, groups=groups, metrics=metrics(values),
                    source=dict(path="training/reports/" + source, pointer=pointer(*selector)))
        for key, value in {
            "calibration": calibration, "language": language, "threshold": threshold,
            "localization": localization, "input_fingerprint": input_fingerprint,
        }.items():
            if value is not None:
                item[key] = value
        run["evaluations"].append(item)

    def standard(self, identity, dataset, source, *, cohort="fit", group_counts=None):
        values = self.read(source)
        stage_sizes = {k: size(v) for k, v in
                       (values.get("counts") or values.get("splits") or values.get("coverage") or {}).items()}
        stage_sizes = {("validation" if k == "calibration" else k): v for k, v in stage_sizes.items()}
        for split, groups in (group_counts or {}).items():
            stage_sizes.setdefault(split, {})["groups"] = groups
        run = self.runs[identity]
        if stage_sizes:
            run["split_counts"] = stage_sizes
        for key in ("dataset_sha256", "annotations_sha256", "dataset_annotations_sha256", "model_sha256", "model_id", "test_raw_roc_auc"):
            if key in values:
                run[key] = values[key]
        threshold = values.get("threshold", values.get("calibration", {}).get("threshold"))
        for split in ("validation", "test"):
            selected = values.get(split)
            selector = (split,)
            if selected is None and split == "validation":
                selected = values.get("calibration", {}).get("validation_metrics")
                selector = ("calibration", "validation_metrics")
            if selected is None:
                continue
            counts = stage_sizes.get(split, {})
            sample_count = values.get("n") if split == "test" and "n" in values else counts.get("samples")
            group_count = values.get("groups") if split == "test" and "groups" in values else counts.get("groups")
            self.add(identity, dataset, cohort, source, selector, selected, split=split,
                     n=sample_count, groups=group_count, threshold=threshold,
                     localization=values.get("localization") if split == "test" else None)

    def sliced(self, identity, dataset, cohort, source, selector, row, *,
               split="test", calibration=None, language=None, unit=None):
        key = "test" if isinstance(row.get("test"), dict) else None
        values = row[key] if key else row
        self.add(identity, dataset, cohort, source, (*selector, key) if key else selector, values,
                 split=split, n=row.get("n", row.get("count", row.get("emails"))),
                 groups=row.get("groups"), calibration=calibration, language=language, unit=unit,
                 threshold=row.get("threshold"), localization=row.get("localization"),
                 input_fingerprint=row.get("test_and_training_input_id"))


def register_original_runs(catalog):
    run = catalog.run
    basic = (
        ("catboost", LEGACY, [PASTED], PASTED, "catboost_metrics.json"),
        ("catboost", LEGACY + "/comparison", [PASTED], PASTED, "catboost_comparison_metrics.json"),
        ("catboost", LEGACY + "/neural", [PASTED], PASTED, "catboost_neural_metrics.json"),
        ("html", LEGACY, [HTML], HTML, "html_metrics.json"),
        ("html", BASELINE, [HTML], HTML, BASELINE + "/html/html_metrics.json"),
        ("html", STAGE + "/historical", [HTML], HTML, STAGE + "/html_historical_fit.json"),
        ("html", STAGE + "/mixed", [HTML, RENDERED], HTML_MIX, STAGE + "/html_mixed_fit.json"),
        ("catboost", STAGE, [PASTED, MAIL, HTML], MIXED_MAIL, STAGE + "/catboost_stage2.json"),
        ("catboost", STAGE + "/without-fast", [PASTED, MAIL, HTML], MIXED_MAIL, STAGE + "/catboost_without_fast.json"),
        ("catboost", STAGE + "/with-fast", [PASTED, MAIL, HTML], MIXED_MAIL, STAGE + "/catboost_with_fast.json"),
        ("fusion-catboost", STAGE, [MAIL, HTML, IMAGES], FUSION_DATA, STAGE + "/fusion_metrics.json"),
    )
    for model, stage, training, dataset, source in basic:
        counts = {"train": 46, "validation": 12, "test": 12} if model == "fusion-catboost" else None
        catalog.standard(run(model, stage, training), dataset, source, group_counts=counts)

    for stage, source in ((LEGACY, "image_metrics.json"), (STAGE, STAGE + "/image.json")):
        catalog.standard(run("image-classic", stage, [IMAGES], "image"), IMAGES, source)
    for stage in (BASELINE, SMOKE):
        catalog.standard(run("resnet18", stage, [IMAGES], "image"), IMAGES, stage + "/image_net_metrics.json")

    source = "check/saved_models.json"
    values = catalog.read(source)
    for model, variant in (("text-style", "text"), ("overall-rules", "overall"), ("fastdetector", "fast_cached")):
        details = {"training_note": "Точные группы старого классификатора не сохранились."} if variant == "text" else {}
        identity = run(model, LEGACY + ("/cached" if variant == "fast_cached" else ""),
                       None if variant == "text" else [], **details)
        catalog.sliced(identity, PASTED, "saved-models", source, (variant,), values[variant])

    text = run("text-style", STAGE, [PASTED], documented_counts_unit="group")
    source = STAGE + "/text_style.json"
    groups = catalog.read(source)["splits"]
    catalog.sliced(text, PASTED, "fit", source, (), dict(catalog.read(source), n=groups["test"] * 2, groups=groups["test"]))
    catalog.runs[text]["split_counts"] = {
        ("validation" if split == "calibration" else split): {"groups": count, "samples": count * 2}
        for split, count in groups.items()
    }

    for stage, source in ((LEGACY, "neural_fast.json"), (LEGACY + "/roberta", "neural_roberta.json"),
                          (STAGE, STAGE + "/fast_detector.json")):
        values = catalog.read(source)
        data = MIXED_MAIL if stage == STAGE else PASTED
        identity = run("fastdetector", stage, [], calibration_datasets=[PASTED, MAIL, HTML] if stage == STAGE else [PASTED],
                       reference_model=values["mask_model"], evaluation_model=values["eval_model"])
        catalog.standard(identity, data, source)

    for stage, prefix in ((LEGACY, "check/"), (STAGE, STAGE + "/")):
        identity = run("paragraphs", stage, [PASTED])
        source = prefix + "paragraphs.json"
        values = catalog.read(source)
        catalog.runs[identity]["split_counts"] = {k: size(v) for k, v in values["counts"].items()}
        for unit in ("document", "paragraph", "sentence"):
            row = values[unit]
            catalog.sliced(identity, PASTED, "paragraph-model", source, (unit,),
                           dict(row, localization=values.get("localization") if unit == "document" else None),
                           unit="email" if unit == "document" else unit)
            catalog.add(identity, PASTED, "paragraph-model", source, (unit, "validation"), row["validation"],
                        split="validation", n=values["counts"]["validation"] if unit == "document" else None,
                        unit="email" if unit == "document" else unit, threshold=row["threshold"])

        identity = run("characters", stage, [MAIL])
        source = prefix + "characters.json"
        catalog.standard(identity, MAIL, source)
        for language, row in catalog.read(source)["by_language"].items():
            if language != "all" and "f1" in row["characters"]:
                catalog.add(identity, MAIL, "fit", source, ("by_language", language, "characters"),
                            row["characters"], n=row["emails"], groups=row["pairs"], language=language)

    for model, stem, dataset in (("xlmr-classification", "multilingual", CLASSIFICATION),
                                 ("xlmr-localization", "spans", LOCALIZATION)):
        for stage in (BASELINE, SMOKE, STAGE):
            training = [dataset, PASTED, MAIL] if stage == STAGE else [dataset]
            identity = run(model, stage, training)
            test_dataset = " + ".join(training) if stage == STAGE else dataset
            source = f"{stage}/{stem}_metrics.json"
            catalog.standard(identity, test_dataset, source)
            values = catalog.read(source)
            for language, row in values.get("by_language", {}).items():
                catalog.sliced(identity, test_dataset, "fit", source, ("by_language", language), row,
                               calibration="native", language=language)
            if stage == STAGE:
                for key, row in values["by_source"].items():
                    name = {"pasted": PASTED, "multilingual": MAIL}.get(key, dataset)
                    catalog.sliced(identity, name, "fit", source, ("by_source", key), row, calibration="native")


def register_comparisons(catalog):
    source = STAGE + "/xlmr_common_benchmark.json"
    for index, row in enumerate(catalog.read(source)["results"]):
        model = "xlmr-localization" if row["task"] == "spans" else "xlmr-classification"
        identity = (model, BASELINE if row["version"] == "baseline" else STAGE)
        catalog.sliced(identity, row["dataset"], "xlmr-common", source, ("results", index), row,
                       calibration=row["calibration"])
        for language, subgroup in row.get("by_language", {}).items():
            catalog.sliced(identity, row["dataset"], "xlmr-common", source, ("results", index, "by_language", language),
                           subgroup, calibration=row["calibration"], language=language)

    source = STAGE + "/xlmr_conservative_calibration.json"
    conservative = catalog.read(source)
    calibration = conservative["calibration"]
    catalog.add(("xlmr-classification", STAGE), " + ".join(conservative["inputs"]), "pooled-calibration",
                source, ("calibration", "validation_metrics"), calibration["validation_metrics"],
                split="validation", n=conservative["validation_examples"], threshold=calibration["threshold"],
                calibration="validation_fpr10")

    source = STAGE + "/xlmr_language_calibration.json"
    for variant, data in catalog.read(source)["variants"].items():
        for language, calibration in data["calibration_by_language"].items():
            catalog.add(("xlmr-classification", STAGE), " + ".join(data["validation_sources"]),
                        "language-calibration", source, ("variants", variant, "calibration_by_language", language,
                        "validation_metrics"), calibration["validation_metrics"], split="validation",
                        threshold=calibration["threshold"], calibration=variant, language=language)
        for dataset, languages in data["test"].items():
            for language, row in languages.items():
                catalog.sliced(("xlmr-classification", STAGE), dataset, "language-calibration", source,
                               ("variants", variant, "test", dataset, language), row, calibration=variant,
                               language=None if language == "all" else language)

    source = STAGE + "/classic_common_benchmark.json"
    values = catalog.read(source)
    for dataset, data in values["datasets"].items():
        for variant, models in data["variants"].items():
            for name, row in models.items():
                model = name.replace("_", "-")
                item = dict(n=row.get("scored", data["test"]), groups=data["groups"] if "scored" not in row else None, **row)
                if "char_f1" in row:
                    item["localization"] = {"char_f1": row["char_f1"]}
                catalog.sliced((model, LEGACY if variant == "baseline" else STAGE), dataset, "classic-common", source,
                               ("datasets", dataset, "variants", variant, name), item)
    for model, stage, name in (("resnet18", BASELINE, "resnet18"), ("image-classic", STAGE, "classic")):
        image = values["image"]
        catalog.sliced((model, stage), IMAGES, "image-common", source, ("image", name),
                       dict(n=image["test"], **image[name]))

    source = STAGE + "/html_common_benchmark.json"
    for variant, datasets in catalog.read(source)["variants"].items():
        identity = ("html", BASELINE if variant == "baseline" else f"{STAGE}/{variant}")
        for key, row in datasets.items():
            dataset = RENDERED if key.startswith("pasted") else HTML
            split = "validation" if key.endswith("validation") else "test"
            catalog.sliced(identity, dataset, "html-common", source, ("variants", variant, key), row, split=split)

    source = STAGE + "/html_feature_ablation.json"
    for variant, data in catalog.read(source)["variants"].items():
        identity = catalog.run("html", f"{STAGE}/features/{variant}", [HTML, RENDERED], features=data["features"])
        catalog.add(identity, HTML_MIX, "html-feature-ablation", source, ("variants", variant, "validation"),
                    data["validation"], split="validation")
        for key, dataset in (("historical", HTML), ("PASTED rendered", RENDERED)):
            catalog.sliced(identity, dataset, "html-feature-ablation", source, ("variants", variant, key), data[key])

    source = STAGE + "/fast_catboost_common_benchmark.json"
    identities = {"FastDetector": ("fastdetector", STAGE), "with_fast": ("catboost", STAGE + "/with-fast"),
                  "without_fast": ("catboost", STAGE + "/without-fast")}
    for variant, data in catalog.read(source)["first_class_test"].items():
        for dataset, row in data.items():
            catalog.sliced(identities[variant], MIXED_MAIL if dataset == "all" else dataset, "fast-common",
                           source, ("first_class_test", variant, dataset), row)

    source = STAGE + "/fusion_common_benchmark.json"
    values = catalog.read(source)
    for variant, data in dict(values["ablations"], legacy=values["legacy"]).items():
        if variant == "legacy":
            identity = ("overall-rules", LEGACY)
        elif variant == "all_blocks":
            identity = ("fusion-catboost", STAGE)
        else:
            identity = catalog.run("fusion-catboost", f"{STAGE}/ablation/{variant}", [MAIL, HTML, IMAGES])
        for dataset, row in data.items():
            catalog.sliced(identity, FUSION_DATA if dataset == "all" else dataset, "fusion-pilot", source,
                           ("legacy", dataset) if variant == "legacy" else ("ablations", variant, dataset), row)


def register_manifests(catalog):
    reports = catalog.root / "training" / "reports"
    for path in sorted(reports.glob("*/metrics_manifest.json")):
        folder = path.parent
        for entry in catalog.read(path.relative_to(reports).as_posix())["models"]:
            report = (folder / entry["report"]).resolve()
            if not report.is_relative_to(folder.resolve()):
                raise ValueError(f"Файл метрик должен быть в каталоге прогона: {report}")
            identity = catalog.run(entry["model"], folder.name + "/" + entry["variant"],
                                   entry["training_datasets"], entry.get("unit", "email"))
            if entry.get("calibration_datasets"):
                catalog.runs[identity]["calibration_datasets"] = entry["calibration_datasets"]
            source = report.relative_to(reports).as_posix()
            if entry.get("positive_controls"):
                key = entry["positive_controls"]
                control = catalog.read(source)["subsets"][key]
                if not control["n"] or control["scored"] != control["n"]:
                    raise ValueError(f"Incomplete positive controls: {source}")
                counts = dict(tp=control["flagged"], fn=control["n"]-control["flagged"])
                catalog.add(identity, entry["test_dataset"], "positive-controls", source, ("subsets",key),
                            dict(recall=counts["tp"]/control["n"], confusion=counts), n=control["n"])
                continue
            if entry.get("negative_controls"):
                key = entry["negative_controls"]
                control = catalog.read(source)["evaluations"][key]
                counts = dict(fp=control["fp"], tn=control["n"]-control["fp"])
                catalog.add(identity, entry["test_dataset"], "negative-controls", source, ("evaluations",key),
                            dict(fpr=control["fpr"], confusion=counts), n=control["n"], threshold=control.get("threshold"))
                continue
            catalog.standard(identity, entry["test_dataset"], source)
            if entry.get("kind_slices"):
                values = catalog.read(source)
                for kind, row in values["by_kind"].items():
                    catalog.add(identity, entry["test_dataset"], kind, source, ("by_kind",kind), row,
                                n=row["count"], groups=row["groups"], threshold=values["threshold"])
            if entry.get("language_slices"):
                values = catalog.read(source)
                for lang, row in values["by_language"].items():
                    catalog.add(identity, entry["test_dataset"], "by-language", source,
                                ("by_language", lang), row, n=row["count"], groups=row.get("groups"),
                                language=lang, threshold=row.get("threshold", values.get("threshold")), localization=row.get("localization"))


def render(catalog):
    fields = ("model", "run", "training_datasets", "dataset", "cohort", "split", "unit", "n", "groups",
              "calibration", "language", "threshold", "f1", "roc_auc", "fpr", "precision", "recall",
              "accuracy", "brier", "char_f1", "tp", "fp", "fn", "tn", "source", "pointer")
    csv_output = io.StringIO(newline="")
    writer = csv.DictWriter(csv_output, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    by_model = {}
    seen = set()
    for (model, _), run in sorted(catalog.runs.items()):
        if model not in NAMES:
            raise ValueError(f"Неизвестный идентификатор модели: {model}")
        by_model.setdefault(model, []).append(run)
        for item in run["evaluations"]:
            key = (model, run["id"], item["source"]["path"], item["source"]["pointer"])
            if key in seen:
                raise ValueError(f"Повторная оценка: {key}")
            seen.add(key)
            scores = {k: v for k, v in item["metrics"].items() if k != "confusion"}
            flattened = dict(item, **scores, **item["metrics"].get("confusion", {}),
                             model=model, run=run["id"], char_f1=item.get("localization", {}).get("char_f1"),
                             training_datasets=" | ".join(run["training_datasets"]) if run["training_datasets"] is not None else "unknown",
                             source=item["source"]["path"], pointer=item["source"]["pointer"])
            writer.writerow({key: flattened.get(key) for key in fields})
    files = {"index.csv": csv_output.getvalue().encode("utf-8-sig")}
    for model, runs in by_model.items():
        doc = dict(schema_version=1, model=model, name=NAMES[model], runs=runs)
        files[f"{model}.json"] = (json.dumps(doc, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")
    return files, len(seen)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="сверить каталог без записи файлов")
    args = parser.parse_args()
    catalog = Catalog(ROOT)
    register_original_runs(catalog)
    register_comparisons(catalog)
    register_manifests(catalog)
    files, count = render(catalog)
    directory = ROOT / "training" / "metrics"
    if args.check:
        stale = [name for name, body in files.items() if not (directory / name).is_file()
                 or (directory / name).read_bytes().replace(b"\r\n", b"\n") != body]
        if stale:
            parser.exit(1, "Каталог устарел: " + ", ".join(stale) + "\n")
    else:
        directory.mkdir(parents=True, exist_ok=True)
        for name, body in files.items():
            path = directory / name
            if path.is_file() and path.read_bytes().replace(b"\r\n", b"\n") == body:
                continue
            temporary = path.with_suffix(path.suffix + ".tmp")
            temporary.write_bytes(body)
            temporary.replace(path)
    print(f"Моделей: {len(files) - 1}, оценок: {count}, файлов-источников: {len(catalog.cache)}")


if __name__ == "__main__":
    main()
