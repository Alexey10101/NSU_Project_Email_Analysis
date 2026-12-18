"""оценка абзацев и предложений по лексике и пунктуации. для запуска достаточно json с весами."""

import json
import math
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path

from mail_context import language
from text_analyze import sigmoid


TOKEN = re.compile(r"[^\W\d_]+|\d+|[^\w\s]", re.UNICODE)
SENTENCE = re.compile(r"\S.*?(?:[.!?]+(?=\s|$)|(?=\r?\n)|$)")
LINE = re.compile(r"[^\r\n]+")
MODEL_PATH = Path(__file__).resolve().parents[1] / "models/paragraphs.json"


def terms(text):
    words = TOKEN.findall(text.casefold())
    yield from words
    for a, b in zip(words, words[1:]):
        yield a + " " + b


def paragraphs(text):
    for line in LINE.finditer(text):
        value = line.group().strip()
        if not value:
            continue
        start = line.start() + len(line.group()) - len(line.group().lstrip())
        yield start, start + len(value)


def decision(text, model):
    weights = model["weights"]
    values = [(weights[word], 1 + math.log(count)) for word, count in Counter(terms(text)).items() if word in weights]
    norm = math.sqrt(sum(x * x for _, x in values))
    return model["bias"] + sum(w * x for w, x in values) / (norm or 1)


def probability(score, cal):
    return sigmoid(score * cal["weight"] + cal["bias"])


@lru_cache(maxsize=3)
def load_model(path):
    return json.loads(path.read_text(encoding="utf-8"))


def suitable(text):
    words = re.findall(r"[^\W\d_]+", text.casefold())
    if not 12 <= len(words) <= 20000:
        return False
    common = {"the", "a", "to", "of", "for", "is", "in", "that", "and", "i", "you", "we", "on", "it"}
    return sum(word.isascii() for word in words) >= .8 * len(words) and any(word in common for word in words)


def analyze(text, path=MODEL_PATH, lang=None):
    if not path.is_file() or len(text) > 200000 or not suitable(text):
        return None
    if (lang or language(text)) != "en":
        return None
    model = load_model(path)
    zones = []
    logits = []
    for start, end in paragraphs(text):
        part = text[start:end]
        logit = decision(part, model)
        logits.append(logit)
        p = probability(logit, model["paragraph"])
        zones.append(dict(zone="paragraph", start=start, end=end, ai_index=round(p, 6),
                          method="lexical", threshold=model["paragraph"]["threshold"]))
    if not logits:
        return None
    for sentence in SENTENCE.finditer(text):
        if len(sentence.group().split()) >= 4:
            p = probability(decision(sentence.group(), model), model["sentence"])
            zones.append(dict(zone="sentence", start=sentence.start(), end=sentence.end(),
                              ai_index=round(p, 6), method="lexical", threshold=model["sentence"]["threshold"]))
    score = probability(max(logits), model["document"])
    best = logits.index(max(logits))
    flagged = sum(z["ai_index"] >= z["threshold"] for z in zones if z["zone"] == "paragraph")
    reasons = [dict(reason=f"абзацев выше своего порога — {flagged} из {len(logits)}"),
               dict(reason=f"наибольший вклад по словам и пунктуации у абзаца №{best + 1}")]
    return dict(status="ok", used_blocks=["paragraphs"], reasons=reasons,
                verdict="AI-Generated" if score >= model["document"]["threshold"] else "Human-Written",
                ai_index=round(score, 6), ai_score=round(100 * score, 1), threshold=model["document"]["threshold"],
                zones=zones, method="lexical", language="en")
