"""
оценивает вложения и встроенные изображения, извлекает exif и qr-коды.
принимает отдельное изображение, письмо eml или папку с письмами.
"""

import argparse
import hashlib
import io
import json
import math
import random
import sys
from collections import defaultdict
from pathlib import Path
from urllib.parse import unquote

import numpy as np
from PIL import Image, ImageFilter, ImageOps

from model_utils import SimilarImages, analyze_path, calculate_metrics, calibrate, print_error, print_json, save_json
from parser import EmailParser, load_image_from_file
from text_analyze import fit_logistic, sigmoid


BASE_DIR = Path(__file__).resolve().parents[1]
DATASET_PATH = BASE_DIR / "datasets/GenImage/data"
MODEL_PATH = BASE_DIR / "models/image_classifier.json"
REPORT_PATH = BASE_DIR / "training/reports/image_metrics.json"
MAX_PIXELS = 25_000_000
FEATURE_LABELS = {
    "detail": "количество мелких деталей",
    "flat": "доля гладких участков",
    "contrast": "контраст яркости",
    "color": "разброс насыщенности",
    "edge_strength": "выраженность границ",
    "texture": "неравномерность мелких деталей",
    "chroma_detail": "мелкие перепады цвета",
    "residual_correlation": "связность остаточной текстуры",
    "texture_tail": "контраст самых мелких деталей",
}
MODEL_FEATURES = {1: list(FEATURE_LABELS)[:6], 2: list(FEATURE_LABELS)}


def read_frame(data):
    with Image.open(io.BytesIO(data)) as original:
        if original.width * original.height > MAX_PIXELS:
            raise ValueError("изображение слишком большое для анализа")
        exif = original.getexif()
        metadata = dict(format=original.format, frames=getattr(original, "n_frames", 1),
                        exif={name: str(exif[tag])[:200] for name, tag in
                              (("make", 271), ("model", 272), ("software", 305)) if tag in exif})
        frame = ImageOps.exif_transpose(original)
        metadata.update(width=frame.width, height=frame.height)
        if "A" in frame.getbands() or "transparency" in frame.info:
            frame = frame.convert("RGBA")
            background = Image.new("RGB", frame.size, "white")
            background.paste(frame, mask=frame.getchannel("A"))
            frame = background
        return frame.convert("RGB"), metadata


def frame_features(frame):
    frame = frame.resize((128, 128), Image.Resampling.LANCZOS)
    rgb = np.asarray(frame, dtype=np.float32) / 255
    luma = frame.convert("L")
    pixels = np.asarray(luma, dtype=np.float32) / 255
    smooth = np.asarray(luma.filter(ImageFilter.GaussianBlur(1)), dtype=np.float32) / 255
    residual = pixels - smooth
    detail = np.abs(residual)
    chroma = rgb[..., (0, 2)] - rgb[..., 1:2]
    blocks = detail.reshape(8, 16, 8, 16).mean(axis=(1, 3))
    small = np.asarray(luma.resize((9, 8), Image.Resampling.LANCZOS))
    perceptual_hash = int.from_bytes(np.packbits(small[:, 1:] > small[:, :-1]).tobytes(), "big")
    features = dict(detail=float(detail.mean()), flat=float((detail < 2 / 255).mean()),
                    contrast=float(pixels.std()), color=float((rgb.max(axis=2) - rgb.min(axis=2)).std()),
                    edge_strength=float(np.abs(np.diff(pixels, axis=0)).mean() +
                                        np.abs(np.diff(pixels, axis=1)).mean()),
                    texture=float(blocks.std()),
                    chroma_detail=float(np.abs(np.diff(chroma, axis=0)).mean() +
                                        np.abs(np.diff(chroma, axis=1)).mean()),
                    residual_correlation=float((residual[:, :-1] * residual[:, 1:]).mean() /
                                               max(float(np.square(residual).mean()), 1e-8)),
                    texture_tail=float(np.quantile(detail, 0.95)))
    return features, perceptual_hash


def image_features(data):
    frame, _ = read_frame(data)
    return frame_features(frame)


def read_qr_codes(frame):
    try:
        import cv2
    except ImportError:
        return [], "unavailable"
    gray = frame.convert("L")
    gray.thumbnail((1200, 1200), Image.Resampling.LANCZOS)
    try:
        found, values, points, _ = cv2.QRCodeDetector().detectAndDecodeMulti(np.asarray(gray))
    except (cv2.error, UnicodeError):
        return [], "decode_error"
    if not found:
        return [], "not_found"
    scale_x = frame.width / gray.width
    scale_y = frame.height / gray.height
    codes = [dict(text=value or None,
                  points=[[round(x * scale_x), round(y * scale_y)] for x, y in outline])
             for value, outline in zip(values, points)]
    return codes, "ok" if any(code["text"] for code in codes) else "undecoded"


class ImageClassifier:
    def __init__(self, model):
        names = MODEL_FEATURES.get(model["version"])
        if names is None or model["features"] != names:
            raise ValueError("неподдерживаемый формат модели изображений")
        size = len(names)
        if any(len(model[key]) != size or not all(math.isfinite(x) for x in model[key])
               for key in ("center", "scale", "weights")) or min(model["scale"]) <= 0:
            raise ValueError("повреждены признаки модели изображений")
        calibration = model.get("calibration")
        if not math.isfinite(model["bias"]) or (calibration is not None and
                (not all(math.isfinite(calibration[key]) for key in ("weight", "bias", "threshold"))
                 or calibration["weight"] < 0 or not 0 <= calibration["threshold"] <= 1)):
            raise ValueError("повреждена калибровка модели изображений")
        self.model = model

    def contributions(self, features):
        model = self.model
        return [(features[name] - center) / scale * weight for name, center, scale, weight
                in zip(model["features"], model["center"], model["scale"], model["weights"])]

    def decision(self, features):
        return self.model["bias"] + sum(self.contributions(features))

    def evaluate(self, features):
        cal = self.model["calibration"]
        probability = sigmoid(cal["weight"] * self.decision(features) + cal["bias"])
        values = dict(zip(self.model["features"], self.contributions(features)))
        reasons, evidence = [], []
        for name in sorted(values, key=lambda key: abs(values[key]), reverse=True)[:2]:
            contribution = values[name] * cal["weight"]
            if abs(contribution) > 0.001:
                direction = "повышает" if contribution > 0 else "снижает"
                reasons.append(f"{FEATURE_LABELS[name]} {direction} оценку")
                evidence.append(dict(feature=name, value=round(features[name], 6),
                                     contribution=round(contribution, 6)))
        verdict = ("AI-Generated" if probability >= cal["threshold"] else "Natural") if cal.get("usable", True) else None
        return dict(image_ai_index=round(probability, 6), image_ai_score=round(probability * 100, 1),
                    image_ai_verdict=verdict, image_ai_status="ok" if verdict else "no_working_threshold",
                    image_ai_reasons=reasons, image_ai_evidence=evidence,
                    image_ai_threshold=cal["threshold"], model_scope=self.model.get("scope", "Tiny-GenImage"))


def load_classifier(path=MODEL_PATH):
    return ImageClassifier(json.loads(path.read_text(encoding="utf-8"))) if path.is_file() else None


def analyze_image(image, classifier, source="file"):
    result = dict(filename=image.filename, content_id=image.content_id, content_type=image.content_type,
                  disposition=image.disposition, source=source, image_ai_index=None, image_ai_score=None,
                  image_ai_verdict=None, image_ai_reasons=[], image_ai_evidence=[], qr_codes=[])
    try:
        frame, metadata = read_frame(image.data)
        features, _ = frame_features(frame)
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as error:
        return dict(result, image_ai_status="image_error", error=str(error))
    codes, qr_status = read_qr_codes(frame)
    result.update(image_features=features, image_ai_status="not_trained", metadata=metadata,
                  qr_codes=codes, qr_status=qr_status)
    if classifier is not None:
        result.update(classifier.evaluate(features))
    return result


def analyze_parsed_email(parsed, classifier=None):
    referenced = {unquote(url[4:]).strip("<>") for url in parsed.image_urls if url.lower().startswith("cid:")}
    available = {image.content_id for image in parsed.images if image.content_id}
    external = sum(url.lower().startswith(("https://", "http://", "//")) for url in parsed.image_urls)
    images = []
    for image in parsed.images:
        inline = (image.disposition == "inline" or image.content_id in referenced or
                  bool(image.content_id and image.disposition != "attachment"))
        images.append(analyze_image(image, classifier, "embedded" if inline else "attachment"))
    counts = dict(total=len(images), scored=sum(value["image_ai_status"] == "ok" for value in images),
                  errors=sum(value["image_ai_status"] == "image_error" for value in images))
    status = "ok" if images else "no_images"
    if images and counts["errors"] == len(images):
        status = "image_error"
    elif images and counts["errors"]:
        status = "partial"
    elif images and not counts["scored"]:
        status = images[0]["image_ai_status"]
    elif not images and (external or referenced):
        status = "images_unavailable"
    return dict(subject=parsed.subject, images=images, image_ai_status=status, counts=counts,
                parse_warnings=parsed.warnings, external_images_count=external,
                unresolved_cid_count=len(referenced - available))


def analyze_email_from_bytes(raw_bytes, classifier=None):
    return analyze_parsed_email(EmailParser().parse_from_bytes(raw_bytes), classifier)


def analyze_email_from_file(file_path, classifier=None):
    return analyze_email_from_bytes(Path(file_path).read_bytes(), classifier)


def read_dataset(directory):
    directory = Path(directory).resolve()
    annotations = directory / "annotations.jsonl"
    strata = defaultdict(list)
    seen = SimilarImages()
    accepted = 0
    lines = [json.loads(line) for line in annotations.read_text(encoding="utf-8").splitlines() if line.strip()]
    part = {"train": 0, "validation": 1, "test": 2}
    for row in sorted(lines, key=lambda item: part[item["split"]]):
        path = (directory / row["file"]).resolve()
        if not path.is_relative_to(directory) or row["ai_label"] not in (0, 1):
            raise ValueError("неверный путь или метка изображения")
        data = path.read_bytes()
        if row.get("sha256") and hashlib.sha256(data).hexdigest() != row["sha256"]:
            raise ValueError(f"изображение не совпадает с разметкой: {path.name}")
        features, fingerprint = image_features(data)
        if not seen.add(fingerprint):
            continue
        accepted += 1
        strata[row["split"], row["ai_label"], row.get("generator") or ""].append(features)

    splits = defaultdict(list)
    rng = random.Random(42)
    separate_test = any(split == "test" for split, _, _ in strata)
    for (split, label, _), rows in sorted(strata.items()):
        rng.shuffle(rows)
        if split == "validation" and not separate_test:
            cutoff = len(rows) // 2
            splits["test"].extend((row, label) for row in rows[cutoff:])
            rows = rows[:cutoff]
        splits[split].extend((row, label) for row in rows)
    if any({label for _, label in splits[split]} != {0, 1} for split in part):
        raise ValueError("в каждом разбиении нужны изображения обоих классов")
    return splits, len(lines) - accepted, hashlib.sha256(annotations.read_bytes()).hexdigest()


def train_classifier(dataset, model_path, report_path):
    splits, removed, digest = read_dataset(dataset)
    train = splits["train"]
    names = MODEL_FEATURES[2]
    vectors = np.array([[features[name] for name in names] for features, _ in train])
    center = vectors.mean(axis=0)
    scale = np.maximum(vectors.std(axis=0), 1e-8)
    labels = [label for _, label in train]
    weights, bias = fit_logistic(((vectors - center) / scale).tolist(), labels, [1.0] * len(labels))
    manifest = Path(dataset) / "manifest.json"
    settings = json.loads(manifest.read_text(encoding="utf-8")).get("settings", {}) if manifest.is_file() else {}
    model = dict(version=2, features=names, center=center.tolist(), scope=settings.get("repo", "GenImage").split("/")[-1],
                 scale=scale.tolist(), weights=weights, bias=bias)
    annotations = [json.loads(line) for line in (Path(dataset) / "annotations.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    model["train_groups"] = sorted({row.get("group", row.get("group_id", row.get("sha256", row["file"])))
                                   for row in annotations if row["split"] == "train"})
    classifier = ImageClassifier(model)
    val_features, val_labels = zip(*splits["validation"])
    cal = calibrate([classifier.decision(row) for row in val_features], list(val_labels), [1.0] * len(val_labels))
    model["calibration"] = cal
    test_features, test_labels = zip(*splits["test"])
    probabilities = [sigmoid(cal["weight"] * classifier.decision(row) + cal["bias"]) for row in test_features]
    report = dict(model_version=model["version"], features=names, dataset_settings=settings,
                  dataset_annotations_sha256=digest, duplicates_removed=removed,
                  counts={split: len(rows) for split, rows in splits.items()}, threshold=cal["threshold"],
                  calibration_usable=cal["usable"], split_seed=42,
                  validation=cal["validation_metrics"],
                  test=calculate_metrics(probabilities, list(test_labels), threshold=cal["threshold"]),
                  scope="выборка GenImage; качество на изображениях из писем не проверялось")
    save_json(model_path, model)
    save_json(report_path, report)
    return report


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("file", type=Path, nargs="?")
    cli.add_argument("--train", action="store_true")
    cli.add_argument("--dataset", type=Path, default=DATASET_PATH)
    cli.add_argument("--model", type=Path, default=MODEL_PATH)
    cli.add_argument("--report", type=Path, default=REPORT_PATH)
    cli.add_argument("--output", type=Path)
    args = cli.parse_args()
    if args.train == (args.file is not None):
        cli.error("выбери --train или укажи файл или папку")
    try:
        if args.train:
            result = train_classifier(args.dataset, args.model, args.report)
        else:
            model = load_classifier(args.model)
            if args.file.is_dir() or args.file.suffix.lower() == ".eml":
                result = analyze_path(args.file, analyze_email_from_file, "image_ai_status", classifier=model)
            else:
                result = analyze_image(load_image_from_file(args.file), model)
        print_json(result, args.output)
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        print_error(error)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
