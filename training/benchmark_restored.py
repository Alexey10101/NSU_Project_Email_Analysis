"""повторная проверка датасетов четвёртого этапа по восстановленным правилам итогового решения."""
from collections import Counter, defaultdict
from email import policy
from email.parser import BytesParser
import html
import random
import argparse

from fit_mail_policy import DATA, ROOT, images, json_rows, Path, EmailParser, save_json, calculate_metrics
from email_analyze import analyze_email_from_bytes, load_models
from transfer_business import english_controls
from build_mail_dataset import make_mail


def run(root):
    reports = ROOT/"training/reports/rtx3060-restored"
    models = load_models(root)

    def evaluate(raw, label, lang):
        final = analyze_email_from_bytes(raw,*models,model_root=root)["overall"]
        if final["verdict"] is None:
            return dict(score=None,status=final["status"],lang=lang,y=label)
        return dict(y=label, lang=lang, score=final["ai_index"], flag=int(final["verdict"].startswith("AI-")),
                    method=final["method"])

    def measure(rows):
        labels = [r["y"] for r in rows]
        m = calculate_metrics([r["flag"] for r in rows],labels)
        raw = calculate_metrics([r["score"] for r in rows],labels)
        m.update(roc_auc=raw["roc_auc"],brier=raw["brier"])
        return m

    def save(name,rows):
        total=len(rows)
        skipped=Counter(r["status"] for r in rows if r["score"] is None)
        rows=[r for r in rows if r["score"] is not None]
        by = {}
        for lang in {r["lang"] for r in rows}:
            sub=[r for r in rows if r["lang"]==lang]
            by[lang]=dict(count=len(sub),**measure(sub))
        out=dict(n=len(rows),total=total,skipped=skipped,test=measure(rows),by_language=by,
                 methods=Counter(r["method"] for r in rows),
                 note="Decisions at saved model-specific thresholds. AUC from overall ai_index.")
        save_json(reports/(name+".json"),out)
        print(name,out["test"],flush=True)

    pics = defaultdict(list)
    for r,data in images("test"):
        pics[r["label"]].append((r,data))
    pairs = defaultdict(dict)
    for r in json_rows(DATA/"mail"):
        pairs[r["group_id"]][r["ai_label"]]=r
    order = list(pairs)
    random.Random(731).shuffle(order)
    counters = Counter()
    mixed, plain = [], []
    for group in order:
        pair = pairs[group]
        lang = pair[0]["language"]
        kind = ("plain","html_text","image_only")[counters[lang]%3]
        counters[lang] += 1
        for y in (0,1):
            raw = (DATA/"mail"/pair[y]["file"]).read_bytes()
            row = evaluate(raw,y,lang)
            plain.append(row)
            if kind=="plain":
                mixed.append(row)
                continue
            input_raw = (DATA/"mail"/pair[0]["file"]).read_bytes() if kind=="image_only" else raw
            msg = BytesParser(policy=policy.default).parsebytes(input_raw)
            if kind=="html_text":
                parsed = EmailParser().parse_from_bytes(raw)
                msg.set_content("<html><body><p>"+html.escape(parsed.text_plain)+"</p></body></html>",subtype="html")
            else:
                pic,data=pics[y].pop()
                ext = Path(pic["file"]).suffix[1:].replace("jpg","jpeg")
                msg.add_attachment(data,maintype="image",subtype=ext,filename="image."+ext)
            mixed.append(evaluate(msg.as_bytes(policy=policy.SMTP),y,lang))
    save("text",plain)
    save("mixed",mixed)
    business = [evaluate(make_mail("Message",r["text"]),r["label"],"en") for r in json_rows(DATA/"business") if r["split"]=="test"]
    save("business",business)
    neg = [evaluate(make_mail("Message",text),0,"en") for text in english_controls()]
    assert len(neg)==230
    neg=[r for r in neg if r["score"] is not None]
    fp=sum(r["flag"] for r in neg)
    save_json(reports/"controls.json",dict(evaluations=dict(restored=dict(n=len(neg),total=230,fp=fp,fpr=fp/len(neg)))))
    print("business controls:",fp,len(neg))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--models",type=Path,required=True)
    run(cli.parse_args().models)
