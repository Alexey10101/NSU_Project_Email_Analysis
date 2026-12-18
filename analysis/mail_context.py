"""язык видимого текста и группировка писем с одинаковой последовательностью html-тегов."""

import re
from collections import Counter, defaultdict
from hashlib import sha256

from py3langid import classify


def language(text):
    # в текстовой части ссылки могут начинаться внутри скобок и занимать несколько тысяч символов
    cleaned = re.sub(r"https?://\S+|www\.\S+", " ", text[:200000], flags=re.I)
    words = [word for word in cleaned.split() if "@" not in word]
    sample = " ".join(re.findall(r"[^\W\d_]+", " ".join(words)))
    if len(sample) < 30:
        return "und"
    code = classify(sample[:3000])[0]
    return "und" if code == "zxx" else code


def template_id(html):
    if not html:
        return None
    tags = re.findall(r"<([a-z0-9]+)\b", html.lower())
    if len(tags) < 10:
        return None
    return sha256(" ".join(tags).encode()).hexdigest()[:16]


def layout_id(html):
    # не учитываем встроенное оформление и текстовые переводы при сравнении вёрстки
    if not html:
        return None
    tags = re.findall(r"<(/?[a-z0-9]+)\b", html.lower())
    inline = {"span", "b", "i", "u", "strong", "em", "font", "small", "mark", "br", "wbr"}
    layout = [tag for tag in tags if tag.lstrip("/") not in inline]
    if sum(not tag.startswith("/") for tag in layout) < 8:
        return None
    return sha256(" ".join(layout).encode()).hexdigest()[:16]


def group_templates(rows):
    counts = Counter(row["template_id"] for row in rows if row.get("template_id"))
    layouts = Counter(row["layout_id"] for row in rows if row.get("layout_id"))
    languages = defaultdict(set)
    for row in rows:
        if row.get("layout_id") and row.get("language", "und") != "und":
            languages[row["layout_id"]].add(row["language"])
    for row in rows:
        if row.get("layout_id"):
            row["layout_count"] = layouts[row["layout_id"]]
            row["layout_languages"] = sorted(languages[row["layout_id"]])
        if row.get("template_id"):
            row["template_count"] = counts[row["template_id"]]
    return counts
