"""Paired business benchmark, identical validation protocol before and after fine-tuning."""
import argparse
import json
from pathlib import Path
import torch

from train_deep import load_records, data_identity, scores_for, metrics_for
from learned_analyze import load_detector, smooth_scores, span_metrics, predicted_spans, span_labels
from mail_policy import merge_regions, load_policy
from model_utils import calibrate, save_json


def measure(stage):
    repo = Path(__file__).resolve().parents[1]
    reports = repo/"training/reports/rtx3060-stage4"
    parts=load_records([repo/"datasets/stage4/business"], [], "spans")
    digest = data_identity(parts, "spans")
    previous=stage/"combined-experimental" if (stage/"combined-experimental").is_dir() else stage/"combined"
    profile=load_policy(previous)
    for folder in ("combined", "business"):
        source=previous if folder=="combined" else stage/folder
        model, tokenizer, meta, device = load_detector("spans",source)
        if folder=="business":
            state=torch.load(stage/folder/"spans/checkpoint-training.pt",weights_only=True,map_location="meta",mmap=True)
            assert state["identity"]["dataset"]==digest==meta["dataset_sha256"]
            assert state["position"]["epoch"]==2
            print("checkpoint",state["position"],flush=True)
        def predict(split):
            _, y, w, examples = scores_for(parts[split],"spans",model,tokenizer,device,192,3)
            assert len(y)==len(parts[split])
            examples = [(t,smooth_scores(v,12),spans) for t,v,spans in examples]
            return [max(x for x in v if x is not None) for t,v,s in examples],y,w,examples
        val = predict("validation")
        cal = calibrate(*val[:3],max_fpr=.10)
        base = meta["calibration"]
        def char_f1_at(t):
            return span_metrics(val[3],dict(base,threshold=t))["char_f1"]
        best = max((char_f1_at(i/100),i/100) for i in range(1,100))
        char_cal = dict(weight=base["weight"],bias=base["bias"],threshold=best[1],validation_char_f1=best[0],
                        usable=True,fitted_on="validation")
        target=stage/("business-calibrated-"+folder)/"spans"
        target.mkdir(parents=True,exist_ok=True)
        for f in (source/"spans").iterdir():
            if f.is_file() and f.name not in ("metadata.json","checkpoint-training.pt") and not (target/f.name).exists():
                (target/f.name).hardlink_to(f)
        save_json(target/"metadata.json",dict(meta,calibration=char_cal,document_calibration=cal,smoothing_radius=12))
        test = predict("test")
        metrics,_ = metrics_for(*test[:3],cal)
        loc=span_metrics(test[3],char_cal)
        splits={s:dict(emails=len(rows),groups=len({r["group"] for r in rows})) for s,rows in parts.items()}
        save_json(reports/("business_"+folder+".json"),dict(test=metrics,validation=cal["validation_metrics"],
                  splits=splits,localization=loc,threshold=cal["threshold"],char_threshold=best[1],
                  dataset_sha256=digest,validation_max_fpr=.10))
        print(folder,metrics,loc,flush=True)
        if folder=="combined":
            orig = dict(meta["document_calibration"],threshold=profile["thresholds"]["en"])
            frozen,_ = metrics_for(*test[:3],orig)
            params=profile["regions"]["en"]
            sums=[0,0,0]
            for t,values,spans in test[3]:
                labels=span_labels(len(t),spans)
                regions=predicted_spans(t,values,dict(base,threshold=params["threshold"]))
                rows=merge_regions(t,regions,params["gap"],params["minimum"])
                sums[0]+=sum(sum(labels[r["start"]:r["end"]]) for r in rows)
                sums[1]+=sum(r["end"]-r["start"] for r in rows)
                sums[2]+=sum(labels)
            save_json(reports/"business_frozen.json",dict(test=frozen,threshold=orig["threshold"],splits=splits,
                      localization=dict(char_f1=2*sums[0]/(sums[1]+sums[2])),dataset_sha256=digest))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--stage",type=Path,required=True)
    measure(cli.parse_args().stage)
