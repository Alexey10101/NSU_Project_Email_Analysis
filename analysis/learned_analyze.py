"""
загружает дообученные текстовые, зональные и визуальные классификаторы.
веса подгружаются локально; проценты выдаются только при наличии калибровки.
"""

import io
import json
from functools import lru_cache
from pathlib import Path

from model_utils import calculate_metrics
from text_analyze import sigmoid


BASE_DIR = Path(__file__).resolve().parents[1]
MODEL_DIR = BASE_DIR / "models"


def device_name():
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


def text_windows(tokenizer, text, max_length):
    return tokenizer(text, max_length=max_length, truncation=True, stride=min(max_length // 4, 64),
                     return_overflowing_tokens=True, return_offsets_mapping=True, padding="max_length")


def text_logits(model, tokenizer, text, device, max_length=256, batch_size=4, spans=False):
    import torch
    if not text.strip():
        return []
    inputs = text_windows(tokenizer, text, max_length)
    offsets = inputs.pop("offset_mapping")
    inputs.pop("overflow_to_sample_mapping", None)
    result = []
    with torch.inference_mode():
        for start in range(0, len(offsets), batch_size):
            batch = {key: torch.tensor(value[start:start + batch_size], device=device) for key, value in inputs.items()}
            output = model(**batch).logits.float().cpu()
            differences = (output[..., 1] - output[..., 0]).tolist()
            if spans:
                for chunk, values in zip(offsets[start:start + batch_size], differences):
                    result.extend((a, b, score) for (a, b), score in zip(chunk, values) if b > a)
            else:
                result.extend(differences)
    return result


def character_scores(text, token_scores):
    # перекрывающиеся окна дают максимальную оценку токена, пробелы остаются без оценки
    result = [None] * len(text)
    for start, end, score in token_scores:
        for index in range(max(0, start), min(len(text), end)):
            old = result[index]
            result[index] = score if old is None else max(old, score)
    return result


def smooth_scores(scores, radius):
    """Mean of available logits in a centered character window, including interior whitespace."""
    if not radius:
        return scores
    totals, counts = [0.0], [0]
    for score in scores:
        totals.append(totals[-1] + (score if score is not None else 0.0))
        counts.append(counts[-1] + int(score is not None))
    result = []
    for i in range(len(scores)):
        a, b = max(0, i - radius), min(len(scores), i + radius + 1)
        n = counts[b] - counts[a]
        result.append((totals[b] - totals[a]) / n if n else None)
    return result


def span_labels(length, spans):
    values = bytearray(length)
    for start, end in spans:
        values[start:end] = b"\x01" * (end - start)
    return values


def predicted_spans(text, scores, calibration):
    regions, start, max_score = [], None, None
    for index, value in enumerate([*scores, None]):
        probability = sigmoid(calibration["weight"] * value + calibration["bias"]) if value is not None else 0.0
        active = value is not None and probability >= calibration["threshold"]
        if active:
            if start is None:
                start, max_score = index, probability
            else:
                max_score = max(max_score, probability)
        elif start is not None:
            regions.append(dict(start=start, end=index, ai_index=round(max_score, 6), text=text[start:index]))
            start, max_score = None, None
    return regions


def span_metrics(examples, calibration):
    tp = fp = fn = tn = 0
    for text, values, spans in examples:
        expected = span_labels(len(text), spans)
        predicted = span_labels(len(text), [(row["start"], row["end"]) for row in predicted_spans(text, values, calibration)])
        for a, b in zip(expected, predicted):
            tp += a and b
            fp += not a and b
            fn += a and not b
            tn += not a and not b
    return dict(char_f1=2 * tp / (2 * tp + fp + fn) if tp else 0.0,
                char_precision=tp / (tp + fp) if tp + fp else 0.0,
                char_recall=tp / (tp + fn) if tp + fn else 0.0,
                confusion=dict(tp=tp, fp=fp, fn=fn, tn=tn))


def vision_transform():
    from torchvision.transforms import Compose, Resize, CenterCrop, ToTensor, Normalize
    return Compose([Resize(256), CenterCrop(224), ToTensor(), Normalize([.485, .456, .406], [.229, .224, .225])])


def image_tensor(data):
    from PIL import Image, ImageOps
    with Image.open(io.BytesIO(data)) as picture:
        if picture.width * picture.height > 25_000_000:
            raise ValueError("слишком большое изображение")
        return vision_transform()(ImageOps.exif_transpose(picture).convert("RGB"))


def probability_result(raw, calibration):
    p = sigmoid(calibration["weight"] * raw + calibration["bias"])
    return dict(ai_index=round(p, 6), ai_score=round(p * 100, 1), threshold=calibration["threshold"],
                verdict=("AI-Edited" if p >= calibration["threshold"] else "Human-Written") if calibration.get("usable", True) else None,
                status="ok" if calibration.get("usable", True) else "no_working_threshold")


@lru_cache(maxsize=3)
def load_detector(task, root=MODEL_DIR):
    import torch
    root = Path(root) / task
    meta = json.loads((root / "metadata.json").read_text(encoding="utf-8"))
    if meta.get("task") != task:
        raise ValueError("неверный тип модели")
    device = device_name()
    if task == "image_net":
        from torchvision.models import resnet18
        model = resnet18(weights=None, num_classes=2)
        model.load_state_dict(torch.load(root / "model.pt", map_location="cpu", weights_only=True))
        tokenizer = None
    else:
        from transformers import AutoTokenizer, AutoModelForSequenceClassification, AutoModelForTokenClassification
        tokenizer = AutoTokenizer.from_pretrained(root, local_files_only=True, use_fast=True)
        loader = AutoModelForTokenClassification if task == "spans" else AutoModelForSequenceClassification
        model = loader.from_pretrained(root, local_files_only=True)
    model = model.to(device).eval()
    if device == "cuda" and task != "image_net":
        model.half()
    return model, tokenizer, meta, device


def analyze_text(text, task="multilingual", root=MODEL_DIR, region_settings=None):
    if not (Path(root) / task / "metadata.json").is_file():
        return dict(status="not_trained", ai_index=None, ai_score=None)
    if not text.strip():
        return dict(status="no_text", ai_index=None, ai_score=None)
    model, tokenizer, meta, device = load_detector(task, Path(root))
    scores = text_logits(model, tokenizer, text, device, meta["max_length"], spans=task == "spans")
    if not scores:
        return dict(status="no_text", ai_index=None, ai_score=None)
    if task == "spans":
        chars = character_scores(text, scores)
        radius = meta.get("smoothing_radius", 0)
        chars = smooth_scores(chars, radius)
        peak = max(x for x in chars if x is not None) if radius else max(value for _, _, value in scores)
        result = probability_result(peak, meta["document_calibration"])
        cal = meta["calibration"]
        if region_settings:
            cal = dict(cal, threshold=region_settings["threshold"])
        regions = predicted_spans(text, chars, cal)
        if region_settings:
            from mail_policy import merge_regions
            regions = merge_regions(text, regions, region_settings["gap"], region_settings["minimum"])
        result["regions"] = [dict(region, zone="body") for region in regions]
    else:
        result = probability_result(max(scores), meta["calibration"])
    return dict(result, model=meta["base_model"], method=task)


def analyze_picture(data, root=MODEL_DIR):
    if not (Path(root) / "image_net" / "metadata.json").is_file():
        return dict(status="not_trained", ai_index=None, ai_score=None)
    import torch
    model, _, meta, device = load_detector("image_net", Path(root))
    with torch.inference_mode():
        values = model(image_tensor(data).unsqueeze(0).to(device))[0].float().tolist()
    return dict(probability_result(values[1] - values[0], meta["calibration"]), method="image_net")
