"""проверка готового профиля на новых парах писем, вложениях, старых оригиналах и прежней пробной выборке."""
import argparse
from collections import defaultdict, Counter
from email import policy
from email.parser import BytesParser
import html
import random

import pyarrow.parquet as pq

from fit_mail_policy import (DATA, ROOT, REPORT, images, read_dataset, json_rows, json, save_json, analyze_picture,
                             combine, analyze_text, span_labels, calculate_metrics, Path, EmailParser)
from email_analyze import analyze_email_from_bytes, load_models
from data_io import text_key
from mail_policy import load_policy
sys_path = str(ROOT / 'scripts')
import sys
sys.path.insert(0,sys_path)
from build_mail_dataset import scrub
from mail_context import language


def measure(rows, t=.5):
    return calculate_metrics([r["p"] for r in rows], [r["y"] for r in rows], [r["w"] for r in rows], threshold=t)


def loc(rows):
    c = sum((r["chars"] for r in rows), Counter())
    tp, fp, fn, tn = c[1, 1], c[0, 1], c[1, 0], c[0, 0]
    return dict(char_f1=2*tp/(2*tp+fp+fn) if tp else 0., char_precision=tp/(tp+fp) if tp else 0.,
                char_recall=tp/(tp+fn) if tp else 0., confusion=dict(tp=tp, fp=fp, fn=fn, tn=tn))


def summary(rows, localization=False):
    result = dict(test=measure(rows), n=len(rows), groups=len({r["group"] for r in rows}), threshold=.5)
    if localization:
        result["localization"] = loc(rows)
    for field in ("language","kind"):
        by = {}
        for value in sorted({r[field] for r in rows}):
            part = [r for r in rows if r[field]==value]
            if {r["y"] for r in part} != {0, 1}:
                continue
            by[value] = dict(count=len(part),groups=len({r["group"] for r in part}), **measure(part))
            if localization:
                by[value]["localization"] = loc(part)
        result["by_"+field] = by
    return result


def chars(r, result, raw):
    text = EmailParser().parse_from_bytes(raw).text_plain
    y = span_labels(len(text),[(s["start"],s["end"]) for s in r["generated_spans"]])
    p = span_labels(len(text),[(s["start"],s["end"]) for s in result["spans"]["regions"]])
    return Counter(zip(y,p))


def evaluate(root):
    policy_data = load_policy(root)
    if policy_data is None:
        raise ValueError("This benchmark requires the archived stage 4 experiment (combined-experimental).")
    image_model, boosting = load_models(root)
    def run(raw):
        report = analyze_email_from_bytes(raw, image_model, boosting, include_learned=True, model_root=root)
        if report["overall"]["status"] != "ok":
            raise ValueError("unscored mail")
        return report
    def outcome(result,y,group,kind,w=1.):
        overall = result["overall"]
        if overall["method"] != "mail_policy":
            raise ValueError("unexpected fallback")
        if (overall["ai_index"]>=.5) != overall["verdict"].startswith("AI-"):
            raise ValueError("decision mismatch")
        return dict(p=overall["ai_index"],y=y,group=group,language=result["language"],kind=kind,w=w)

    imgs = defaultdict(list)
    vision = []
    for r,data in images("test"):
        imgs[r["label"]].append((r,data))
        vision.append(dict(p=analyze_picture(data,root)["ai_index"],y=r["label"],w=1.))
    save_json(REPORT/"image_test.json",dict(test=measure(vision,policy_data["image_threshold"]),n=len(vision),
              groups=len(vision),threshold=policy_data["image_threshold"]))
    pairs = defaultdict(dict)
    for r in json_rows(DATA/"mail"):
        if r["split"]!="test":
            raise ValueError("unexpected split")
        pairs[r["group_id"]][r["ai_label"]]=r
    prev, texts = set(),set()
    for part in ("mail","june","july"):
        folder = ROOT/"datasets/stage3"/part
        for r in json_rows(folder):
            prev.update([r["group_id"],r["source_sha256"]])
            texts.add(text_key(EmailParser().parse_from_bytes((folder/r["file"]).read_bytes()).text_plain))
    for r in json.loads((ROOT/"datasets/stage3/controls.json").read_text("utf8")):
        prev.update([r["group_id"],r["source_sha256"]])
        texts.add(text_key(r["text"]))
    order = list(pairs)
    random.Random(731).shuffle(order)
    counters = Counter()
    mixed, plain = [], []
    for i,group in enumerate(order):
        pair = pairs[group]
        if set(pair)!={0,1} or group in prev or pair[0]["source_sha256"] in prev:
            raise ValueError("source collision")
        lang = pair[0]["language"]
        kind = ("plain","html_text","image_only")[counters[lang]%3]
        counters[lang] += 1
        for y in (0,1):
            raw = (DATA/"mail"/pair[y]["file"]).read_bytes()
            parsed = EmailParser().parse_from_bytes(raw)
            key = text_key(parsed.text_plain)
            if key in texts:
                raise ValueError("text collision")
            texts.add(key)
            out = run(raw)
            row = outcome(out,y,group,"plain")
            row["chars"] = chars(pair[y],out,raw)
            plain.append(row)
            if kind=="plain":
                mixed.append(row)
                continue
            input_raw = (DATA/"mail"/pair[0]["file"]).read_bytes() if kind=="image_only" else raw
            msg = BytesParser(policy=policy.default).parsebytes(input_raw)
            if kind=="html_text":
                msg.set_content("<html><body><p>"+html.escape(parsed.text_plain)+"</p></body></html>",subtype="html")
            else:
                pic, data = imgs[y].pop()
                ext = Path(pic["file"]).suffix[1:].replace("jpg","jpeg")
                msg.add_attachment(data,maintype="image",subtype=ext,filename="image."+ext)
            final = run(msg.as_bytes(policy=policy.SMTP))
            if kind=="image_only" and "image_net" not in final["overall"]["signals"]:
                raise ValueError("unscored image")
            mixed.append(outcome(final,y,group,kind))
        if (i+1)%40==0:
            print("groups",i+1,flush=True)
    for name, result in (("text",summary(plain,True)),("mixed",summary(mixed))):
        result["disjoint_groups_sources_and_text"] = True
        result["synthetic_edits"] = True
        save_json(REPORT/(name+".json"),result)
        print(name,result["test"],flush=True)
    pilot = []
    for r in read_dataset(ROOT/"datasets/stage2/fusion"):
        if r["split"]!="test":
            continue
        out = run(r["path"].read_bytes())
        block = out["overall"]
        pilot.append(dict(p=block["ai_index"],y=r["target"],w=r["weight"],method=block["method"],
                          t=block["threshold"],flag=block["verdict"].startswith("AI-")))
    m = calculate_metrics([float(r["flag"]) for r in pilot],[r["y"] for r in pilot],[r["w"] for r in pilot])
    threshold_adjusted = [r["p"]*(1-r["t"])/(r["p"]*(1-r["t"])+(1-r["p"])*r["t"]) for r in pilot]
    adjusted = calculate_metrics(threshold_adjusted,[r["y"] for r in pilot],[r["w"] for r in pilot])
    m.update(roc_auc=adjusted["roc_auc"],brier=adjusted["brier"])
    save_json(REPORT/"pilot.json",dict(test=m,n=len(pilot),groups=12,reused_test=True,threshold=.5,
              methods=dict(Counter(r["method"] for r in pilot)), fast=False))
    print("pilot",m,flush=True)


def controls(root, seq):
    import torch
    from learned_analyze import load_detector
    settings = load_policy(root)
    folder = DATA/"humanual-email"
    old = set()
    for part in ("train","val"):
        old.update(pq.read_table(next(folder.glob(part+"-*.parquet")),columns=["post_id"])["post_id"].to_pylist())
    rows = pq.read_table(next(folder.glob("test-*.parquet")),columns=["post_id","completion"]).to_pylist()
    seen = set()
    controls = []
    for r in rows:
        t = " ".join(scrub(r["completion"]).split())
        if not 20<=len(t.split())<=180 or r["post_id"] in old or text_key(t) in seen or language(t)!="en":
            continue
        controls.append(t)
        seen.add(text_key(t))
        old.add(r["post_id"])
    if not controls:
        raise ValueError("no English controls")
    result = {}
    for task,model,name in (("spans",root,"mail_policy"),("multilingual",root,"classifier_before"),("multilingual",seq,"classifier_after")):
        scores = [analyze_text(t,task,model) for t in controls]
        threshold = settings["thresholds"]["en"] if task=="spans" else scores[0]["threshold"]
        fp = sum(x["ai_index"]>=threshold for x in scores)
        result[name] = dict(n=len(controls),fp=fp,fpr=fp/len(controls),threshold=threshold)
    save_json(REPORT/"business_controls.json",dict(dataset="snap-stanford/humanual-email",subset="test, one per thread, English 20-180 words",
              evaluations=result, positive_labels=False))
    print("business",result,flush=True)
    baseline = []
    for r in json_rows(DATA/"seq"):
        if r["split"] == "test":
            x = analyze_text(r["text"],"multilingual",root)
            baseline.append(dict(p=x["ai_index"], y=r["label"],w=1.))
    threshold=baseline and x["threshold"]
    save_json(REPORT/"seq_before.json",dict(n=len(baseline),threshold=threshold,test=measure(baseline,threshold)))
    state=torch.load(seq/"multilingual/checkpoint-training.pt",map_location="meta",mmap=True,weights_only=True)
    assert state["position"]["epoch"]==2
    assert state["identity"]["dataset"]==json.loads((REPORT/"multilingual_metrics.json").read_text("utf8"))["dataset_sha256"]
    print("checkpoint",state["position"],flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--models",type=Path,required=True)
    cli.add_argument("--seq",type=Path,required=True)
    args=cli.parse_args()
    evaluate(args.models)
    controls(args.models,args.seq)
