"""экспериментальная оценка письма по коротким последовательностям символов."""

import json
import math
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path
from unicodedata import normalize

from text_analyze import sigmoid


MODEL_PATH = Path(__file__).resolve().parents[1] / "models/characters.json"


def clean_text(text):
    text = re.sub(r"https?://\S+|www\.\S+|\S{1,100}@\S+", " ", text[:40000], flags=re.I)
    return " ".join(normalize("NFKC", text).split())


def features(text, mode):
    # в шаблоне сохраняются регистр и пунктуация, алфавит не важен
    sequences = {}
    if mode in ("letters", "both"):
        sequences["l"] = text.casefold()
    if mode in ("shape", "both"):
        sequences["s"] = "".join("A" if ch.isupper() else "a" if ch.isalpha() else "0" if ch.isdigit() else ch for ch in text)
    values = {}
    for key, line in sequences.items():
        counts = Counter(line[i:i+n] for n in (2, 3, 4) for i in range(len(line) - n + 1))
        total = math.sqrt(sum(v * v for v in counts.values())) or 1
        values.update({key + term: count / total for term, count in counts.items()})
    return values


def decision(text, model):
    values = features(text, model["mode"])
    return model["bias"] + sum(model["weights"].get(k, 0) * v for k, v in values.items())


def probability(text, model):
    if model["scope"] == "lines":
        lines = (clean_text(line) for line in text[:40000].splitlines())
        best = max((decision(s, model) for s in lines if len(s) >= 15), default=None)
        if best is not None:
            return sigmoid(best)
    return sigmoid(decision(clean_text(text), model))


@lru_cache(maxsize=3)
def load_model(path):
    return json.loads(path.read_text(encoding="utf-8"))


def analyze(text, language, path=MODEL_PATH):
    if not path.is_file() or language == "und":
        return None
    model = load_model(path)
    if language not in model["languages"]:
        return None
    if len(clean_text(text)) < 30:
        return None
    score = probability(text, model)
    return dict(status="experimental", language=language, ai_index=round(score, 6), ai_score=round(score * 100, 1),
                threshold=model["threshold"], method="character_ngrams", included_in_overall=False)
