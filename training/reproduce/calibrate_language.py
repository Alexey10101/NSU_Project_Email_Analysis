from collections import defaultdict
from pathlib import Path
import json
import sys
repo,data,models,reports=map(Path,sys.argv[1:])
sys.path[:0]=[str(repo/folder) for folder in ("analysis","training")]
from data_io import load_records
from learned_analyze import load_detector
from model_utils import calibrate, calculate_metrics, save_json
from text_analyze import sigmoid
from train_deep import scores_for

task="multilingual"
model,tokenizer,meta,device=load_detector(task,models)
sources={"LLMTrace Classification":([repo/"datasets/training_sources/llmtrace"],[]),
         "PASTED":([],[data/"pasted"]),"Multilingual":([],[data/"multilingual"])}
sets={}
for name,(paths,emails) in sources.items():
    source=load_records(paths,emails,task)
    sets[name]={}
    for split in ("validation","test"):
        rows=source[split]
        scores,_,_,_=scores_for(rows,task,model,tokenizer,device,meta["max_length"],4)
        assert len(scores)==len(rows)
        sets[name][split]=[(row,p) for row,p in zip(rows,scores)]

global_cal=json.loads((reports/"xlmr_conservative_calibration.json").read_text(encoding="utf-8"))["calibration"]
configurations={}
for mode,names in (("llmtrace_calibration",("LLMTrace Classification",)),("pooled_calibration",tuple(sets))):
    rows=[pair for name in names for pair in sets[name]["validation"]]
    groups=defaultdict(list)
    for row,raw in rows:
        groups[row["language"]].append((row,raw))
    fitted={}
    support={}
    for lang in ("en","ru"):
        sample=groups[lang]
        counts=[len({row["group"] for row,_ in sample if row["label"]==label}) for label in (0,1)]
        if min(counts)>=20:
            fitted[lang]=calibrate([p for _,p in sample],[r["label"] for r,_ in sample],
                                   [r["weight"] for r,_ in sample],max_fpr=.10)
            support[lang]=counts
    result={}
    for name in sets:
        scored=defaultdict(list)
        for row,raw in sets[name]["test"]:
            cal=fitted.get(row["language"],global_cal)
            p=sigmoid(cal["weight"]*raw+cal["bias"])
            entry=(row,p,int(p>=cal["threshold"]))
            scored[row["language"]].append(entry)
            scored["all"].append(entry)
        result[name]={}
        for lang,sample in scored.items():
            y=[r["label"] for r,_,_ in sample]
            if set(y)!={0,1}: continue
            w=[r["weight"] for r,_,_ in sample]
            decisions=calculate_metrics([d for _,_,d in sample],y,w)
            ranking=calculate_metrics([p for _,p,_ in sample],y,w)
            result[name][lang]=dict(n=len(sample),groups=len({r["group"] for r,_,_ in sample}),**dict(decisions,roc_auc=ranking["roc_auc"],brier=ranking["brier"]))
        print(mode,name,[(lang, round(m["f1"],3),round(m["fpr"],3)) for lang,m in result[name].items() if lang in ("all","en","ru")],flush=True)
    configurations[mode]=dict(validation_sources=names,support_per_class=support,calibration_by_language=fitted,test=result)
save_json(reports/"xlmr_language_calibration.json",dict(task=task,target_validation_fpr=.10,fallback=global_cal,variants=configurations))
