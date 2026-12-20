"""проверка восстановленного итогового решения по каждому локальному письму с сохранением обезличенных результатов."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"analysis"))
from email_analyze import analyze_email, load_models
from model_utils import save_json


def init(path):
    global root, models
    root = path
    models = load_models(root)


def score(file):
    return analyze_email(file,*models,model_root=root)["overall"]


def check(path):
    if (path/"fusion").exists() or (path/"mail_policy.json").exists():
        raise ValueError("the baseline must have no learned override")
    data = ROOT / "datasets/Кейс_1/AI_generated_emails"
    old = json.loads((ROOT/"training/data/rtx3060-baseline-case/summary.json").read_text("utf8"))
    before = {Path(r["file"]): r["overall"] for r in old}
    files = sorted(data.rglob("*.eml"))
    if set(files) != set(before) or len(files)!=1941 or len(before)!=len(old):
        raise ValueError("case inventory has changed")
    methods = Counter()
    groups = {}
    mismatches = Counter()
    with ProcessPoolExecutor(max_workers=5, initializer=init, initargs=(path,)) as pool:
        for i,(file,result) in enumerate(zip(files,pool.map(score,files,chunksize=8)),1):
            group = file.parent.name if file.parent != data else "other"
            counts = groups.setdefault(group,dict(n=0,scored=0,flagged=0))
            counts["n"] += 1
            counts["scored"] += int(result.get("verdict") is not None)
            counts["flagged"] += int((result.get("verdict") or "").startswith("AI-"))
            if group=="samples_prompt":
                methods[result["method"]] += 1
            for key in ("verdict","method","ai_index","threshold"):
                if before[file].get(key)!=result.get(key):
                    mismatches[key]+=1
            if i%500==0:
                print(i,flush=True)
    # проверяем диагностические поля обученных моделей и оба пути выполнения на одном примере для каждого метода.
    init(path)
    samples={}
    for file in files:
        samples.setdefault(before[file]["method"], file)
    checked = {}
    for method, file in samples.items():
        result = analyze_email(file,*models,learned=True,model_root=root)
        checked[method] = all(result["overall"].get(k)==before[file].get(k)
                              for k in ("verdict","method","ai_index","threshold"))
    prompt=groups["samples_prompt"]
    summary=dict(total=len(files),subsets=groups,generated_methods=methods,generated_recall=prompt["flagged"]/prompt["n"],
                 differences_from_baseline=mismatches,learned_mode_spot_checks=checked,
                 note="All overall decisions recomputed. Separate learned heads checked once per decision method.")
    save_json(ROOT/"training/reports/rtx3060-restored/case.json",summary)
    print(summary,flush=True)
    assert prompt["flagged"]==prompt["scored"]==prompt["n"]==1850 and not mismatches and all(checked.values())


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--models",type=Path,required=True)
    check(cli.parse_args().models)
