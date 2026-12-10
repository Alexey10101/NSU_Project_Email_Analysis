"""объединяет калиброванные оценки анализаторов, учитывая отсутствие отдельных зон."""

import hashlib
import json
from functools import lru_cache
from pathlib import Path

from text_analyze import sigmoid


BLOCKS = ("catboost", "html", "fast", "multilingual", "spans", "image", "image_net")
FEATURES = tuple(name for block in BLOCKS for name in (block, block + "_present"))
BASE_DIR = Path(__file__).resolve().parents[1]


def scores(report):
    images = report["images"]["images"]
    return dict(catboost=report["catboost"].get("ai_index"),
                html=report["html"].get("html_ai_index") if report["html"].get("html_ai_status") == "ok" else None,
                fast=report.get("neural", {}).get("neural_ai_index"),
                multilingual=report.get("multilingual", {}).get("ai_index"), spans=report.get("spans", {}).get("ai_index"),
                image=max((row["image_ai_index"] for row in images if row.get("image_ai_status") == "ok"), default=None),
                image_net=max((row["learned"]["ai_index"] for row in images if row.get("learned", {}).get("status") == "ok"), default=None))


def vector(values):
    return [value for name in BLOCKS for value in (values[name] if values[name] is not None else .5, int(values[name] is not None))]


def fingerprints(root):
    root = Path(root)
    paths = ["catboost_metadata.json", "catboost_calibration.json", "catboost_email_model.json", "html_classifier.json",
             "html_calibration.json", "image_classifier.json", "fast_calibration.json"]
    for name in ("multilingual", "spans", "image_net"):
        paths.extend(str(path.relative_to(root)).replace("\\", "/") for path in sorted((root / name).glob("*"))
                     if path.is_file() and path.name != "checkpoint-training.pt")
    result = {}
    for name in paths:
        path = root / name
        if path.is_file():
            with path.open("rb") as file:
                result[name] = hashlib.file_digest(file, "sha256").hexdigest()
    return result


@lru_cache(maxsize=2)
def load_fusion(root):
    root = Path(root)
    folder = root / "fusion"
    if not (folder / "metadata.json").is_file():
        return None
    from catboost import CatBoostClassifier
    metadata = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
    if metadata["feature_names"] != list(FEATURES) or metadata["base_models"] != fingerprints(root):
        raise ValueError("итоговый catboost требует перекалибровки после изменения базовых моделей")
    path = folder / "model.json"
    if hashlib.sha256(path.read_bytes()).hexdigest() != metadata["model_sha256"]:
        raise ValueError("контрольная сумма итогового catboost не совпала")
    model = CatBoostClassifier()
    model.load_model(str(path), format="json")
    return model, metadata


def evaluate_fusion(report, root):
    loaded = load_fusion(Path(root))
    if loaded is None:
        return None
    from catboost import Pool
    model, metadata = loaded
    values = scores(report)
    if not any(value is not None for value in values.values()):
        return None
    pool = Pool([vector(values)], feature_names=list(FEATURES))
    logit = float(model.predict(pool, prediction_type="RawFormulaVal")[0])
    cal = metadata["calibration"]
    p = sigmoid(cal["weight"] * logit + cal["bias"])
    shap = model.get_feature_importance(pool, type="ShapValues", thread_count=2)[0][:-1]
    reasons = [f"{FEATURES[i]}: вклад {float(shap[i]):+.3f}" for i in sorted(range(len(shap)), key=lambda i: abs(shap[i]), reverse=True)[:3]]
    return dict(ai_index=round(p, 6), ai_score=round(p * 100, 1), threshold=cal["threshold"],
                verdict=("AI-Generated" if p >= cal["threshold"] else "Human-Written") if cal.get("usable", True) else None,
                status="ok" if cal.get("usable", True) else "no_working_threshold", method="fusion_catboost",
                used_blocks=[key for key, value in values.items() if value is not None], reasons=reasons)
