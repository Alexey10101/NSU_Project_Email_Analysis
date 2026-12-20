"""Opt-in signal-specific thresholds for the stage 4 model directory."""
import json
from functools import lru_cache

from html_local import score as html_score
from mail_specialist import fingerprint


@lru_cache(maxsize=3)
def load_policy(root):
    path = root / "mail_policy.json"
    if not path.is_file():
        return None
    from fusion_analyze import load_fusion
    policy = json.loads(path.read_text(encoding="utf-8"))
    _, meta = load_fusion(root)
    if (policy["models"] != meta["base_models"] or policy["fallback"] != meta["model_sha256"]
            or policy["spans"] != fingerprint(root)):
        raise ValueError("профиль не соответствует весам анализаторов")
    return policy


def merge_regions(text, regions, gap, minimum):
    merged = []
    for row in regions:
        if merged and row["start"] - merged[-1]["end"] <= gap:
            previous = merged[-1]
            previous["end"] = row["end"]
            previous["ai_index"] = max(previous["ai_index"], row["ai_index"])
        else:
            merged.append(dict(row))
    return [dict(row, text=text[row["start"]:row["end"]]) for row in merged if row["end"]-row["start"] >= minimum]


def signals(report, parsed, root):
    images = [r["learned"]["ai_index"] for r in report["images"]["images"]
              if r.get("learned", {}).get("status") == "ok"]
    return dict(lang=report["language"], long_html=bool(parsed.text_html and len((parsed.text_plain or parsed.extracted_text_from_html).split()) > 180), spans=report.get("spans", {}).get("ai_index"),
                image_net=max(images, default=None), html_local=html_score(parsed, root))


def combine(data, policy):
    """Align each decision boundary to 0.5. Output is a ranking score, not a posterior."""
    text_limit = policy["thresholds"].get(data["lang"])
    if text_limit is None or data["spans"] is None:
        return None
    if data["html_local"] is not None or data["image_net"] is not None:
        text_limit = max(text_limit, policy["mixed_text_floor"])
    if data["long_html"]:
        text_limit = None
    limits = {"spans": text_limit, "image_net": policy["image_threshold"],
              "html_local": policy["html_threshold"]}
    evidence = {}
    for key, threshold in limits.items():
        p = data[key]
        if p is None or threshold is None:
            continue
        if not (0 <= p <= 1 and 0 < threshold < 1):
            raise ValueError("недопустимая оценка или порог")
        a = p * (1-threshold)
        evidence[key] = dict(ai_index=p, threshold=threshold, relative_score=a / (a + threshold * (1-p)))
    if not evidence:
        return None
    key = max(evidence, key=lambda k: evidence[k]["relative_score"])
    score = evidence[key]["relative_score"]
    flagged = any(x["ai_index"] >= x["threshold"] for x in evidence.values())
    labels = {"spans": "фрагменты текста", "image_net": "изображение", "html_local": "HTML"}
    reasons = [f'{labels[k]} — оценка {v["ai_index"]:.3f}, порог {v["threshold"]:.3f}'
               for k, v in sorted(evidence.items(), key=lambda item: -item[1]["relative_score"])]
    return dict(status="ok", ai_index=score, ai_score=round(score*100, 1), threshold=.5, reasons=reasons,
                method="mail_policy", score_type="threshold_normalized", used_blocks=list(evidence),
                signals=evidence, leading_signal=key, verdict="AI-Edited" if flagged else "Human-Written")
