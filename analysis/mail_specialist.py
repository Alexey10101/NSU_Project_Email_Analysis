"""Opt-in RU/EN text-only detector for plain EML. Does not change the default ensemble."""
import argparse
import hashlib
import json
from pathlib import Path

from learned_analyze import analyze_text
from mail_context import language
from model_utils import print_json
from parser import EmailParser


def fingerprint(root):
    paths = ("metadata.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json")
    result = {}
    for name in paths:
        with (root / "spans" / name).open("rb") as file:
            result[name] = hashlib.file_digest(file, "sha256").hexdigest()
    return result


def load_profile(root):
    profile = json.loads((root / "mail_thresholds.json").read_text(encoding="utf-8"))
    if profile["sha256"] != fingerprint(root):
        raise ValueError("профиль рассчитан для других весов или калибровки")
    return profile


def predict(raw, root, profile):
    mail = EmailParser().parse_from_bytes(raw)
    text = mail.text_plain or ""
    lang = language(text)
    if not text or mail.text_html or mail.images or lang not in profile["thresholds"]:
        return dict(status="out_of_scope", language=lang, verdict=None, ai_index=None)
    score = analyze_text(text, "spans", root)
    if score.get("status") != "ok":
        return score
    threshold = profile["thresholds"][lang]
    flagged = score["ai_index"] >= threshold
    return dict(score, language=lang, threshold=threshold, method="spans_mail_ru_en",
                verdict="AI-Edited" if flagged else "Human-Written", coordinate_space="text_plain")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("file", type=Path)
    cli.add_argument("--models", type=Path, required=True)
    cli.add_argument("--output", type=Path)
    args = cli.parse_args()
    result = predict(args.file.read_bytes(), args.models, load_profile(args.models))
    print_json(result, args.output)
