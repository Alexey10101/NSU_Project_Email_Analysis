from pathlib import Path
import math
import sys
import numpy as np

repo,data,reports=map(Path,sys.argv[1:])
sys.path.insert(0,str(repo/"analysis"))
from html_analyze import FEATURE_NAMES, MODEL_FEATURE_NAMES, extract_all_features, feature_vector
from model_utils import calibrate, calculate_metrics, read_dataset, save_json
from parser import EmailParser
from text_analyze import fit_logistic, sigmoid

parser=EmailParser()
parts={}
for split in ("train","validation","test"):
    rows=[row for row in read_dataset(data/"html_mixed") if row["split"]==split]
    result=[]
    for row in rows:
        parsed=parser.parse_from_file(row["path"])
        features=feature_vector(extract_all_features(parsed.text_html,parsed.headers,parsed.text_plain))
        family="PASTED rendered" if row["annotation"].get("provenance") else "historical"
        result.append((features,row["target"],row["weight"],row["group_id"],family))
    parts[split]=result
groups={
    "markup": (*FEATURE_NAMES[:6],"emphasis_ratio","text_tag_ratio"),
    "links_and_headers": FEATURE_NAMES[6:],
    "visible_text": ("visible_word_count","visible_avg_sentence_len","visible_vocab_ttr"),
}
result={}
for excluded in (None,*groups):
    keep=[i for i,name in enumerate(MODEL_FEATURE_NAMES) if not excluded or name not in groups[excluded]]
    name="all_features" if excluded is None else f"without_{excluded}"
    def unpack(rows):
        return np.array([row[0] for row in rows])[:,keep], [r[1] for r in rows], [r[2] for r in rows]
    x,y,w=unpack(parts["train"])
    mean=np.average(x,axis=0,weights=w)
    scale=np.maximum(np.sqrt(np.average((x-mean)**2,axis=0,weights=w)),1e-8)
    coef,bias=fit_logistic(((x-mean)/scale).tolist(),y,w)
    def logits(x): return (((x-mean)/scale)@np.array(coef)+bias).tolist()
    vx,vy,vw=unpack(parts["validation"])
    cal=calibrate(logits(vx),vy,vw)
    result[name]={"validation":cal["validation_metrics"],"features":[MODEL_FEATURE_NAMES[i] for i in keep]}
    for domain in ("historical","PASTED rendered"):
        rows=[row for row in parts["test"] if row[-1]==domain]
        tx,ty,tw=unpack(rows)
        p=[sigmoid(cal["weight"]*value+cal["bias"]) for value in logits(tx)]
        result[name][domain]=dict(groups=len({row[3] for row in rows}),n=len(rows),
                                test=calculate_metrics(p,ty,tw,cal["threshold"]))
    print(name, [(d,round(result[name][d]["test"]["f1"],3),round(result[name][d]["test"]["roc_auc"],3),
                  round(result[name][d]["test"]["fpr"],3)) for d in ("historical","PASTED rendered")],flush=True)

save_json(reports/"html_feature_ablation.json",dict(feature_sets=groups,variants=result,
    scope="all comparisons use the same fixed data, each threshold fitted on validation"))
