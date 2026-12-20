"""экспериментальная оценка локальных правок HTML для совместимых моделей объединения признаков."""
import json
import re
from collections import Counter
from pathlib import Path

from bs4 import BeautifulSoup
from text_analyze import sigmoid


def features(mail):
    soup = BeautifulSoup(mail.text_html, "html.parser")
    for tag in soup(["script", "head", "style"]):
        tag.decompose()
    marks = soup.find_all(["strong", "em"])
    lengths = [len(t.get_text(" ", strip=True).split()) for t in marks]
    words = mail.extracted_text_from_html.split()
    html = Counter(re.findall(r"\w+", mail.extracted_text_from_html.casefold()))
    plain = Counter(re.findall(r"\w+", mail.text_plain.casefold()))
    common = sum((html & plain).values())
    overlap = common / max(1, sum((html | plain).values()))
    nodes = list(soup.stripped_strings)
    return dict(longest_emphasis=max(lengths, default=0), marked_fraction=sum(lengths) / max(1, len(words)),
                marked_count=len(marks), lone_mark=int(len(marks) == 1),
                marked_in_prose=sum(bool(t.find_next_sibling(string=True) and t.find_next_sibling(string=True).strip())
                                    for t in marks),
                divergent_words=min(20, sum((html - plain).values())) if overlap > .75 else 0,
                close_alternatives=overlap if overlap < 1 else 0,
                inner_caps=sum(len(re.findall(r"\b[a-z]+\s+[A-Z][a-z]+", node)) for node in nodes) / max(1, len(words)),
                joined_words=sum(len(re.findall(r"[a-z][A-Z][a-z]|[a-z][.!?][A-Z]", s)) for s in nodes),
                repeated_tokens=len(re.findall(r"\b(\w+)\s+\1\b", " ".join(words), flags=re.I)))


def score(mail, root):
    if not mail.text_html:
        return None
    model = json.loads((Path(root) / "html_local.json").read_text(encoding="utf-8"))
    data = features(mail)
    logit = model["bias"] + sum(w * (data[k] - m) / s for k, w, m, s in
                               zip(model["keys"], model["weights"], model["mean"], model["scale"], strict=True))
    cal = model["calibration"]
    return sigmoid(cal["weight"] * logit + cal["bias"])
