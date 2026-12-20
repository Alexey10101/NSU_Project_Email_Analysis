"""Frozen business candidates on previously seen benchmarks. Diagnostic transfer, no fitting."""
import argparse
from collections import Counter
import sys
from pathlib import Path
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/name) for name in ("scripts","analysis")]
from build_mail_dataset import scrub
from data_io import json_rows, text_key
from learned_analyze import analyze_text, span_labels
from mail_context import language
from model_utils import calculate_metrics, save_json
from parser import EmailParser

DATA = ROOT/"datasets/stage4"
REPORT = ROOT/"training/reports/rtx3060-stage4"


def english_controls():
    source=DATA/"humanual-email"
    old=set()
    for part in ("train","val"):
        old.update(pq.read_table(next(source.glob(part+"-*.parquet")),columns=["post_id"])["post_id"].to_pylist())
    seen=set()
    for r in pq.read_table(next(source.glob("test-*.parquet")),columns=["post_id","completion"]).to_pylist():
        text=" ".join(scrub(r["completion"]).split())
        if not 20<=len(text.split())<=180 or r["post_id"] in old or text_key(text) in seen or language(text)!="en":
            continue
        seen.add(text_key(text))
        old.add(r["post_id"])
        yield text


def measure(stage):
    controls=list(english_controls())
    if len(controls)!=230:
        raise ValueError("unexpected control count")
    source=list(json_rows(DATA/"mail"))
    original={r["file"]: EmailParser().parse_from_bytes((DATA/"mail"/r["file"]).read_bytes()).text_plain for r in source}
    used={text_key(r["text"]) for r in json_rows(DATA/"business")}
    if used.intersection(text_key(t) for t in [*original.values(),*controls]):
        raise ValueError("duplicate business text")
    negatives={}
    for name in ("combined","business"):
        root=stage/("business-calibrated-"+name)
        scores=[analyze_text(t,"spans",root) for t in controls]
        threshold=scores[0]["threshold"]
        fp=sum(s["verdict"]=="AI-Edited" for s in scores)
        negatives[name]=dict(n=len(controls),fp=fp,fpr=fp/len(controls),threshold=threshold)
        records=[]
        for r in source:
            text=original[r["file"]]
            s=analyze_text(text,"spans",root)
            y=span_labels(len(text),[(x["start"],x["end"]) for x in r["generated_spans"]])
            p=span_labels(len(text),[(x["start"],x["end"]) for x in s["regions"]])
            records.append(dict(language=r["language"],label=r["ai_label"],score=s["ai_index"],chars=Counter(zip(y,p))))
        def stats(rows):
            m=calculate_metrics([r["score"] for r in rows],[r["label"] for r in rows],threshold=threshold)
            c=sum((r["chars"] for r in rows),Counter())
            tp=c[1,1]
            return m,dict(char_f1=2*tp/(2*tp+c[1,0]+c[0,1]) if tp else 0.)
        m,loc=stats(records)
        out=dict(test=m,localization=loc,n=len(records),groups=len(records)//2,threshold=threshold,by_language={},
                 diagnostic=True,reused_test=True)
        for lang in ("ru","en"):
            subset=[r for r in records if r["language"]==lang]
            metrics,local=stats(subset)
            out["by_language"][lang]=dict(count=len(subset),groups=len(subset)//2,**metrics,localization=local)
        save_json(REPORT/("transfer_"+name+".json"),out)
        print(name,m,loc,negatives[name],flush=True)
    save_json(REPORT/"transfer_controls.json",dict(evaluations=negatives,positive_labels=False,reused_test=True))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--stage",type=Path,required=True)
    measure(cli.parse_args().stage)
