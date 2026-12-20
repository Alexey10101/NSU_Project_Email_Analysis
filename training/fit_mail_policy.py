"""подбор и сохранение профиля по апрельским письмам, прежней валидации ансамбля и новым изображениям."""
import argparse
from collections import defaultdict
import hashlib
import itertools
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
from data_io import json_rows
from fusion_analyze import load_fusion
from learned_analyze import (load_detector, text_logits, character_scores, smooth_scores, predicted_spans,
                             span_labels, analyze_picture, analyze_text)
from mail_context import language
from mail_policy import combine, merge_regions
from mail_specialist import load_profile
from html_local import score as html_score
from parser import EmailParser
from model_utils import save_json, calculate_metrics, read_dataset

DATA = ROOT / "datasets/stage4"
IMAGES = DATA / "images"
REPORT = ROOT / "training/reports/rtx3060-stage4"


def images(split):
    rows = json.loads((IMAGES / "manifest.json").read_text("utf8"))["rows"]
    for row in rows:
        if row["split"] == split:
            data = (IMAGES / row["file"]).read_bytes()
            if hashlib.sha256(data).hexdigest() != row["sha256"]:
                raise ValueError("image mismatch")
            yield row, data


def fit_regions(root):
    model, tokenizer, meta, device = load_detector("spans", root)
    if device != "cuda":
        raise RuntimeError("CUDA required")
    sets = defaultdict(list)
    folder = ROOT/"datasets/stage3/mail"
    for r in json_rows(folder):
        if r["split"] != "validation":
            continue
        text = EmailParser().parse_from_bytes((folder/r["file"]).read_bytes()).text_plain
        values = text_logits(model, tokenizer, text, device, meta["max_length"], spans=True)
        chars = smooth_scores(character_scores(text, values), meta["smoothing_radius"])
        y = span_labels(len(text), [(a["start"],a["end"]) for a in r["generated_spans"]])
        sets[r["language"]].append((text, chars, y))
    settings, results = {}, {}
    for lang, rows in sets.items():
        scores = []
        for threshold in (.43, .30, .55, .65):
            cal = dict(meta["calibration"], threshold=threshold)
            predictions = [(text, predicted_spans(text, x, cal), y) for text,x,y in rows]
            for gap, minimum in itertools.product((0, 12, 32), (0, 16)):
                tp = actual = marked = 0
                for text, regions, y in predictions:
                    actual += sum(y)
                    for z in merge_regions(text, regions, gap, minimum):
                        marked += z["end"]-z["start"]
                        tp += sum(y[z["start"]:z["end"]])
                scores.append(dict(threshold=threshold, gap=gap, minimum=minimum, char_f1=2*tp/(actual+marked)))
        best = max(scores, key=lambda x:x["char_f1"])
        settings[lang] = {k:best[k] for k in ("threshold","gap","minimum")}
        results[lang] = dict(n=len(rows), candidates=scores, selected=best)
        print(lang, best, flush=True)
    return settings, results


def fit(source, profile_dir, target):
    _, meta = load_fusion(source)
    profile = load_profile(profile_dir)
    if any(meta["base_models"]["spans/"+name] != value for name,value in profile["sha256"].items()):
        raise ValueError("wrong profile")
    regions, results = fit_regions(source)
    validation = []
    for r in read_dataset(ROOT/"datasets/stage2/fusion"):
        if r["split"] != "validation":
            continue
        parsed = EmailParser().parse_from_bytes(r["path"].read_bytes())
        text = parsed.text_plain or parsed.extracted_text_from_html
        lang = language(text)
        if lang not in profile["thresholds"]:
            continue
        pics = [analyze_picture(i.data, source)["ai_index"] for i in parsed.images]
        values = dict(lang=lang, long_html=bool(parsed.text_html and len(text.split()) > 180), spans=analyze_text(text,"spans",source)["ai_index"],
                      html_local=html_score(parsed,source), image_net=max(pics,default=None))
        validation.append((values,r["target"],r["weight"]))
    # оцениваем долю ложных срабатываний на вложениях отдельно от текста письма.
    pictures = [(analyze_picture(data, source)["ai_index"], row["label"]) for row,data in images("validation")]
    policy = dict(thresholds=profile["thresholds"], regions=regions, models=meta["base_models"],
                  fallback=meta["model_sha256"], spans=profile["sha256"])
    # добавляем все апрельские пары из валидации, чтобы оценка коротких писем
    # на обоих языках меньше зависела от прежней пробной выборки.
    april = ROOT / "datasets/stage3/mail"
    for r in json_rows(april):
        if r["split"] == "validation":
            parsed = EmailParser().parse_from_bytes((april/r["file"]).read_bytes())
            text = parsed.text_plain
            validation.append((dict(lang=language(text), long_html=False, spans=analyze_text(text,"spans",source)["ai_index"],
                              image_net=None, html_local=None), r["ai_label"], 1.0))
    options = []
    for image_t, html_t, floor in itertools.product((.555, .65, .75, .85), (.29, .45, .60, .75, .90), (.0,.7,.8,.9)):
        trial = dict(policy, image_threshold=image_t, html_threshold=html_t, mixed_text_floor=floor)
        ps = [combine(x,trial)["ai_index"] for x,_,_ in validation]
        mail = calculate_metrics(ps,[y for _,y,_ in validation],[w for _,_,w in validation])
        im = calculate_metrics([x for x,_ in pictures],[y for _,y in pictures], threshold=image_t)
        k = len(validation) - 152
        old = calculate_metrics(ps[:k],[y for _,y,_ in validation[:k]],[w for _,_,w in validation[:k]])
        options.append(dict(image_threshold=image_t, html_threshold=html_t, mixed_text_floor=floor, mail=mail, images=im, legacy=old))
    def rank(x):
        mail, im = x["mail"], x["images"]
        excess = max(0, x["legacy"]["fpr"]-.2) + max(0, mail["fpr"]-.2) + max(0, im["fpr"]-.15)
        return (-excess, mail["f1"]+im["f1"], mail["roc_auc"], -mail["fpr"], -im["fpr"])
    chosen = max(options,key=rank)
    policy.update({k:chosen[k] for k in ("html_threshold","image_threshold","mixed_text_floor")})
    target.mkdir(parents=True,exist_ok=False)
    for name in [*meta["base_models"],"fusion/metadata.json","fusion/model.json"]:
        path = target/name
        path.parent.mkdir(parents=True,exist_ok=True)
        path.hardlink_to(source/name)
    save_json(target/"mail_policy.json", policy)
    save_json(REPORT/"selection.json", dict(localization=results, mixed_validation_n=len(validation),
              validation_images=len(pictures), selected=chosen, candidates=options, policy=policy))
    print("Selected", chosen, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", type=Path, required=True)
    cli.add_argument("--profile", type=Path, required=True)
    cli.add_argument("--target", type=Path, required=True)
    args = cli.parse_args()
    fit(args.source, args.profile, args.target)
