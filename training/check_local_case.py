"""локальная проверка писем с сохранением счётчиков и обезличенных данных для продолжения."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"analysis"))
from email_analyze import analyze_email, load_models
from mail_policy import load_policy
from model_utils import save_json


def evaluate(root,cache):
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    base = ROOT/"datasets/Кейс_1/AI_generated_emails"
    files = sorted(base.rglob("*.eml"))
    if sum(f.parent.name=="samples_prompt" for f in files)!=1850:
        raise ValueError("unexpected number of generated examples")
    models = load_models(root)
    policy = load_policy(root)
    if policy is None:
        raise ValueError("This benchmark requires the archived stage 4 experiment (combined-experimental).")
    digest = hashlib.sha256(json.dumps(policy,sort_keys=True).encode())
    for name in ("mail_policy","email_analyze","learned_analyze","html_local","fusion_analyze","parser"):
        digest.update((ROOT/"analysis"/(name+".py")).read_bytes())
    version = digest.hexdigest()
    stats = {}
    methods = Counter()
    for i,f in enumerate(files,1):
        split = f.parent.name if f.parent != base else "other"
        counts = stats.setdefault(split,dict(n=0,scored=0,flagged=0,errors=0))
        counts["n"] += 1
        key = hashlib.sha256(version.encode()+f.read_bytes()).hexdigest()
        path = cache / (key+".json")
        if path.exists():
            item = json.loads(path.read_text("utf8"))
        else:
            report = analyze_email(f,*models,learned=True,model_root=root)
            overall = report["overall"]
            item = dict(method=overall["method"],scored=overall.get("verdict") is not None,
                        flagged=(overall.get("verdict") or "").startswith("AI-"))
            save_json(path,item)
        counts["scored"] += int(item["scored"])
        counts["flagged"] += int(item["flagged"])
        counts["errors"] += int(not item["scored"])
        if split=="samples_prompt":
            methods[item["method"]] += 1
        if i%250==0:
            print("processed",i,flush=True)
    data = stats["samples_prompt"]
    result = dict(total=len(files),subsets=stats,model_id=version,generated_methods=methods,
                  generated_recall=data["flagged"]/data["n"],used_for_training=False,
                  note="Only samples_prompt used as labeled positives. No verified negatives.")
    save_json(ROOT/"training/reports/rtx3060-stage4/case.json",result)
    print(result,flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--models",type=Path,required=True)
    cli.add_argument("--cache",type=Path,required=True)
    args=cli.parse_args()
    evaluate(args.models,args.cache)
