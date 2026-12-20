"""
собирает результаты анализаторов письма в один json.
нейросетевой анализ включается отдельно, так как требует весов моделей.
"""

import argparse
import json
import sys
from functools import partial
from pathlib import Path
from zipfile import BadZipFile

import boosting_analyze
import char_analyze
import fragment_analyze
import html_analyze
import image_analyze
import text_analyze
from email_inputs import EMAIL_HEADER, MAX_EMAIL_SIZE, MAX_ZIP_SIZE, email_data, zip_emails
from mail_context import group_templates, language, layout_id, template_id
from model_utils import analyze_path, print_error, print_json, save_json
from parser import EmailParser


IMAGE_WEIGHT = 0.2
BODY_PREVIEW_LIMIT = 12_000
MODEL_DIR = Path(__file__).resolve().parents[1] / "models"


def calibrate_neural(result, root):
    path = Path(root) / "fast_calibration.json"
    if not path.is_file() or result.get("neural_discrepancy") is None:
        return result
    from neural_analyze import DEFAULT_REF_MODEL, DEFAULT_EVAL_MODEL
    from text_analyze import sigmoid
    report = json.loads(path.read_text(encoding="utf-8"))
    if (report["mask_model"], report["eval_model"]) != (DEFAULT_REF_MODEL, DEFAULT_EVAL_MODEL):
        return result
    cal = report["calibration"]
    p = sigmoid(cal["weight"] * result["neural_discrepancy"] + cal["bias"])
    return dict(result, neural_ai_index=round(p, 6), neural_ai_score=round(p * 100, 1),
                neural_ai_verdict=("AI-Edited" if p >= cal["threshold"] else "Human-Written") if cal.get("usable", True) else None)


def learned_results(report, parsed, root, policy=None):
    from learned_analyze import analyze_text, analyze_picture
    text = parsed.text_plain or parsed.extracted_text_from_html
    for name in ("multilingual", "spans"):
        if name == "spans" and policy and report["language"] in policy["regions"]:
            lang = report["language"]
            block = analyze_text(text, name, root, region_settings=policy["regions"][lang])
            if block.get("status") == "ok":
                threshold = policy["thresholds"][lang]
                block.update(threshold=threshold, verdict="AI-Edited" if block["ai_index"] >= threshold else "Human-Written")
            report[name] = block
        else:
            report[name] = analyze_text(text, name, root)
    if text and report["multilingual"].get("ai_index") is not None:
        report["zones"].append(dict(zone="body", start=0, end=len(text), ai_index=report["multilingual"]["ai_index"], method="multilingual"))
    report["zones"].extend(report["spans"].get("regions", []))
    if parsed.subject:
        subject = analyze_text(parsed.subject, "multilingual", root)
        if subject.get("ai_index") is not None:
            report["zones"].append(dict(zone="subject", start=0, end=len(parsed.subject), ai_index=subject["ai_index"], method="multilingual_short"))
    for image, row in zip(parsed.images, report["images"]["images"]):
        if row.get("image_ai_status") != "image_error":
            try:
                row["learned"] = analyze_picture(image.data, root)
            except (OSError, ValueError, RuntimeError) as error:
                row["learned"] = dict(status="image_error", error=str(error), ai_index=None)


def load_models(model_dir=boosting_analyze.MODEL_PATH.parent):
    path = model_dir / boosting_analyze.MODEL_PATH.name
    boosting = None
    if path.is_file() or model_dir != boosting_analyze.MODEL_PATH.parent:
        boosting = boosting_analyze.BoostingClassifier(
            path, model_dir / boosting_analyze.CALIBRATION_PATH.name,
            model_dir / boosting_analyze.METADATA_PATH.name)
    image_path = model_dir / "image_classifier.json"
    return image_analyze.load_classifier(image_path if image_path.is_file() else image_analyze.MODEL_PATH), boosting


def overall_score(catboost, images, image_weight):
    if not 0 <= image_weight <= 1:
        raise ValueError("вес изображений должен быть от 0 до 1")
    index, threshold = catboost["ai_index"], catboost.get("threshold")
    result = dict(ai_index=index, ai_score=catboost["ai_score"], verdict=catboost["verdict"],
                  status=catboost["status"], method="paragraphs" if catboost.get("method") == "lexical" else "catboost", threshold=threshold,
                  used_blocks=catboost.get("used_blocks", []),
                  reasons=[row["reason"] for row in catboost["reasons"]])
    image = max((row for row in images if row["image_ai_status"] == "ok"),
                key=lambda row: row["image_ai_index"], default=None)
    if image is None or image_weight == 0:
        return result
    score = image["image_ai_index"]
    if index is None:
        result.update(method="image_only", used_blocks=["image_score"])
        index, threshold = score, image["image_ai_threshold"]
    else:
        source = result["method"]
        result.update(method=f"weighted_{source}_image", used_blocks=[*result["used_blocks"], "image_score"],
                      image_weight=image_weight, **{source + "_ai_index": index})
        index = (1 - image_weight) * index + image_weight * score
    result.update(ai_index=round(index, 6), ai_score=round(index * 100, 1), threshold=threshold,
                  verdict="AI-Generated" if index >= threshold else "Human-Written", status="experimental",
                  image_signal=dict(filename=image["filename"], ai_index=score),
                  reasons=[*result["reasons"], *image["image_ai_reasons"]])
    return result


def analyze_email_from_bytes(raw_bytes, image_model=None, boosting_model=None, image_weight=IMAGE_WEIGHT,
                             include_body=False, include_neural=False, include_learned=False, model_root=MODEL_DIR,
                             include_fusion=True):
    parsed = EmailParser().parse_from_bytes(raw_bytes)
    text = text_analyze.analyze_parsed_email(parsed, include_body=include_body)
    cleaned_text = text.pop("cleaned_text")
    body = text.pop("original_body", "")
    html = html_analyze.analyze_parsed_email(parsed, model_path=Path(model_root) / "html_classifier.json",
                                           calibration_path=Path(model_root) / "html_calibration.json")
    images = image_analyze.analyze_parsed_email(parsed, image_model)
    features = boosting_analyze.extract_email_features(parsed, text, html)
    neural_result = None
    if include_neural:
        settings = boosting_model.metadata.get("neural") if boosting_model is not None else None
        neural_result = calibrate_neural(boosting_analyze.score_neural(cleaned_text, settings), model_root)
    catboost = boosting_analyze.analyze_parsed_email(parsed, classifier=boosting_model, features=features,
                                                   neural_result=neural_result)
    raw_text = parsed.text_plain or parsed.extracted_text_from_html or ""
    lang = language(raw_text)
    lexical = None
    if not include_neural and "neural_features" not in catboost.get("used_blocks", []):
        lexical = fragment_analyze.analyze(raw_text, Path(model_root) / "paragraphs.json", lang)
    result = dict(text=text, html=html, images=images, catboost=catboost, zones=[],
                  language=lang, template_id=template_id(parsed.text_html), layout_id=layout_id(parsed.text_html),
                  overall=overall_score(lexical or catboost, images["images"], image_weight))
    characters = char_analyze.analyze(raw_text, lang, Path(model_root) / "characters.json")
    if characters:
        result["characters"] = characters
    if lexical:
        result["zones"] = lexical.pop("zones")
        result["paragraphs"] = lexical
        for zone in result["zones"]:
            zone["coordinate_space"] = "text_plain" if parsed.text_plain else "extracted_html"
    if parsed.subject:
        subject = text_analyze.extract_all_features(parsed.subject)
        result["zones"].append(dict(zone="subject", start=0, end=len(parsed.subject), method="text_features",
                                    ai_index=subject["text_ai_score"] / 100, status="experimental"))
    if raw_text and text.get("text_ai_score") is not None:
        result["zones"].append(dict(zone="body", start=0, end=len(raw_text), ai_index=text["text_ai_score"] / 100,
                                    method="text_features", coordinate_space="text_plain" if parsed.text_plain else "extracted_html"))
    if parsed.text_html and html.get("html_ai_index") is not None:
        result["zones"].append(dict(zone="html", start=0, end=len(parsed.text_html), ai_index=html["html_ai_index"], method="html_features",
                                    status="experimental", threshold=html.get("html_ai_threshold")))
    if include_body:
        result["body_preview"] = dict(text=body[:BODY_PREVIEW_LIMIT], truncated=len(body) > BODY_PREVIEW_LIMIT)
    if include_neural:
        result["neural"] = dict(subject=parsed.subject, **neural_result)
    if include_learned:
        from mail_policy import load_policy, signals, combine
        root = Path(model_root)
        policy = load_policy(root) if include_fusion else None
        learned_results(result, parsed, root, policy)
        if include_fusion:
            from fusion_analyze import evaluate_fusion
            combined = combine(signals(result, parsed, root), policy) if policy else None
            if combined is None:
                combined = evaluate_fusion(result, model_root, raw_text, parsed)
            if combined is not None:
                result["overall"] = combined
                result["zones"] = [row for row in result["zones"] if row["ai_index"] is not None]
    if lang != "en" and result["overall"]["method"] in ("catboost", "weighted_catboost_image"):
        result["overall"]["status"] = "experimental_language"
        result["overall"]["reasons"].append("качество текстовой модели для этого языка не подтверждено")
    return result


def analyze_email(file_path, image_model=None, boosting_model=None, neural=None, image_weight=IMAGE_WEIGHT,
                  learned=False, model_root=MODEL_DIR):
    path = Path(file_path)
    if path.stat().st_size > MAX_EMAIL_SIZE:
        raise ValueError("письмо превышает 16 МиБ")
    data = email_data(path.read_bytes())
    if not EMAIL_HEADER.match(data):
        raise ValueError("не удалось найти заголовки письма eml")
    result = analyze_email_from_bytes(data, image_model, boosting_model, image_weight,
                                      include_neural=neural is True, include_learned=learned, model_root=model_root)
    if callable(neural):
        result["neural"] = neural(file_path)
        result["neural"].pop("cleaned_text", None)
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("file", type=Path, help="письмо eml, папка или архив zip")
    cli.add_argument("--output", type=Path)
    cli.add_argument("--report-dir", type=Path, help="общая сводка и отдельный json для каждого письма")
    cli.add_argument("--neural", action="store_true")
    cli.add_argument("--learned", action="store_true", help="использовать дообученные модели и итоговый catboost")
    cli.add_argument("--models", type=Path, default=boosting_analyze.MODEL_PATH.parent)
    cli.add_argument("--image-weight", type=float, default=IMAGE_WEIGHT, help="вес изображений в общей оценке от 0 до 1")
    args = cli.parse_args()
    try:
        images, boosting = load_models(args.models)
        model_root = MODEL_DIR if args.models.resolve() in (MODEL_DIR / "neural", MODEL_DIR / "comparison") else args.models
        if args.file.is_file() and args.file.suffix.lower() == ".zip":
            if args.file.stat().st_size > MAX_ZIP_SIZE:
                raise ValueError("архив превышает 64 МиБ")
            analyze = partial(analyze_email_from_bytes, image_model=images, boosting_model=boosting,
                              image_weight=args.image_weight, include_neural=args.neural, include_learned=args.learned,
                              model_root=model_root)
            result = zip_emails(args.file, analyze)
        else:
            result = analyze_path(args.file, analyze_email, image_model=images, boosting_model=boosting,
                                  neural=args.neural, image_weight=args.image_weight, learned=args.learned, model_root=model_root)
        if isinstance(result, list):
            group_templates(result)
        if args.report_dir:
            summary = []
            for index, row in enumerate(result if isinstance(result, list) else [result], 1):
                name = f"{index:05d}.json"
                save_json(args.report_dir / name, row)
                summary.append(dict(file=row.get("file", str(args.file)), report=name,
                                    status=row.get("status", "ok"), overall=row.get("overall")))
            save_json(args.report_dir / "summary.json", summary)
            print(f"отчётов: {len(summary)}")
        if args.output or not args.report_dir:
            print_json(result, args.output)
    except (OSError, ValueError, KeyError, ImportError, RuntimeError, BadZipFile) as error:
        print_error(error)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
