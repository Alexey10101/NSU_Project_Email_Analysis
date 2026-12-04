"""
собирает результаты анализаторов письма в один json.
нейросетевой анализ включается отдельно, так как требует весов моделей.
"""

import argparse
import sys
from functools import partial
from pathlib import Path
from zipfile import BadZipFile

import boosting_analyze
import html_analyze
import image_analyze
import text_analyze
from email_inputs import MAX_ZIP_SIZE, zip_emails
from model_utils import analyze_path, print_error, print_json
from parser import EmailParser


IMAGE_WEIGHT = 0.2
BODY_PREVIEW_LIMIT = 12_000


def load_models(model_dir=boosting_analyze.MODEL_PATH.parent):
    path = model_dir / boosting_analyze.MODEL_PATH.name
    boosting = None
    if path.is_file() or model_dir != boosting_analyze.MODEL_PATH.parent:
        boosting = boosting_analyze.BoostingClassifier(
            path, model_dir / boosting_analyze.CALIBRATION_PATH.name,
            model_dir / boosting_analyze.METADATA_PATH.name)
    return image_analyze.load_classifier(), boosting


def overall_score(catboost, images, image_weight):
    if not 0 <= image_weight <= 1:
        raise ValueError("вес изображений должен быть от 0 до 1")
    index, threshold = catboost["ai_index"], catboost.get("threshold")
    result = dict(ai_index=index, ai_score=catboost["ai_score"], verdict=catboost["verdict"],
                  status=catboost["status"], method="catboost", threshold=threshold,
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
        result.update(method="weighted_catboost_image", used_blocks=[*result["used_blocks"], "image_score"],
                      image_weight=image_weight, catboost_ai_index=index)
        index = (1 - image_weight) * index + image_weight * score
    result.update(ai_index=round(index, 6), ai_score=round(index * 100, 1), threshold=threshold,
                  verdict="AI-Generated" if index >= threshold else "Human-Written", status="experimental",
                  image_signal=dict(filename=image["filename"], ai_index=score),
                  reasons=[*result["reasons"], *image["image_ai_reasons"]])
    return result


def analyze_email_from_bytes(raw_bytes, image_model=None, boosting_model=None, image_weight=IMAGE_WEIGHT,
                             include_body=False, include_neural=False):
    parsed = EmailParser().parse_from_bytes(raw_bytes)
    text = text_analyze.analyze_parsed_email(parsed, include_body=include_body)
    cleaned_text = text.pop("cleaned_text")
    body = text.pop("original_body", "")
    html = html_analyze.analyze_parsed_email(parsed)
    images = image_analyze.analyze_parsed_email(parsed, image_model)
    features = boosting_analyze.extract_email_features(parsed, text, html)
    neural_result = None
    if include_neural:
        settings = boosting_model.metadata.get("neural") if boosting_model is not None else None
        neural_result = boosting_analyze.score_neural(cleaned_text, settings)
    catboost = boosting_analyze.analyze_parsed_email(parsed, classifier=boosting_model, features=features,
                                                   neural_result=neural_result)
    result = dict(text=text, html=html, images=images,
                  catboost=catboost, overall=overall_score(catboost, images["images"], image_weight))
    if include_body:
        result["body_preview"] = dict(text=body[:BODY_PREVIEW_LIMIT], truncated=len(body) > BODY_PREVIEW_LIMIT)
    if include_neural:
        result["neural"] = dict(subject=parsed.subject, **neural_result)
    return result


def analyze_email(file_path, image_model=None, boosting_model=None, neural=None, image_weight=IMAGE_WEIGHT):
    result = analyze_email_from_bytes(Path(file_path).read_bytes(), image_model, boosting_model, image_weight,
                                      include_neural=neural is True)
    if callable(neural):
        result["neural"] = neural(file_path)
        result["neural"].pop("cleaned_text", None)
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("file", type=Path, help="письмо eml, папка или архив zip")
    cli.add_argument("--output", type=Path)
    cli.add_argument("--neural", action="store_true")
    cli.add_argument("--models", type=Path, default=boosting_analyze.MODEL_PATH.parent)
    cli.add_argument("--image-weight", type=float, default=IMAGE_WEIGHT, help="вес изображений в общей оценке от 0 до 1")
    args = cli.parse_args()
    try:
        images, boosting = load_models(args.models)
        if args.file.is_file() and args.file.suffix.lower() == ".zip":
            if args.neural:
                raise ValueError("для анализа zip с --neural сначала распакуй письма eml в папку")
            if args.file.stat().st_size > MAX_ZIP_SIZE:
                raise ValueError("архив превышает 64 МиБ")
            analyze = partial(analyze_email_from_bytes, image_model=images, boosting_model=boosting,
                              image_weight=args.image_weight)
            result = zip_emails(args.file, analyze)
        else:
            result = analyze_path(args.file, analyze_email, image_model=images, boosting_model=boosting,
                                  neural=args.neural, image_weight=args.image_weight)
        print_json(result, args.output)
    except (OSError, ValueError, KeyError, ImportError, RuntimeError, BadZipFile) as error:
        print_error(error)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
