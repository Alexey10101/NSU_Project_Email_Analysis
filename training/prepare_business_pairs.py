"""Produce author- and thread-disjoint research pairs only from Humanual's training split."""
from collections import Counter
import json
import random
import re
from pathlib import Path
import pyarrow.parquet as pq

from prepare_mail_pairs import ROOT, MODEL, LocalWriter, acceptable, detect_language, digest, generate, normalize, save_json
from build_mail_dataset import scrub
from data_io import text_key

BASE = ROOT/"datasets/stage4"
SOURCE = BASE/"humanual-email"


def read(part):
    return pq.read_table(next(SOURCE.glob(part+"-*.parquet")),columns=["post_id","user_id","completion"]).to_pylist()


def prepare(cache):
    writer = LocalWriter(MODEL)
    if writer.device != "cuda":
        raise RuntimeError("CUDA required")
    blocked = read("test")+read("val")
    threads = {r["post_id"] for r in blocked}
    seen = {text_key(scrub(r["completion"])) for r in blocked}
    source = read("train")
    random.Random(474).shuffle(source)
    taken = Counter()
    jobs = {"train":[], "validation":[], "test":[]}
    for r in source:
        post, user = r["post_id"], r["user_id"]
        if not user or not post or post in threads:
            continue
        key = digest("author:"+str(user))
        bucket = int(key[:8],16)%10
        split = "train" if bucket<6 else "validation" if bucket<8 else "test"
        if taken[user]>=6 or len(jobs[split])>=350:
            continue
        original = normalize(scrub(r["completion"]))
        if text_key(original) in seen or not 25<=len(original.split())<=160 or detect_language(original)!="en":
            continue
        words = list(re.finditer(r"\S+",original))
        rng = random.Random("business-v1:"+text_key(original))
        n = min(len(words)-4, rng.randint(12,32))
        starts = list(range(len(words)-n+1))
        rng.shuffle(starts)
        for start in starts:
            a,b = words[start].start(), words[start+n-1].end()
            excerpt = original[a:b]
            if not re.search(r"[\[\]<>@]|https?://", excerpt) and len(re.findall(r"[^\W\d_]+",excerpt))>=10:
                break
        else:
            continue
        threads.add(post)
        seen.add(text_key(original))
        taken[user]+=1
        path = cache/(digest(writer.revision+excerpt)+".json")
        jobs[split].append((original,a,b,excerpt,path,key,digest("thread:"+str(post))))
    output = BASE/"business"
    output.mkdir(exist_ok=True)
    records = []
    for split,limit in (("train",150),("validation",42),("test",72)):
        count=0
        print("eligible",split,len(jobs[split]),flush=True)
        for i in range(0,len(jobs[split]),16):
            batch=jobs[split][i:i+16]
            missing=[j for j in batch if not j[4].exists()]
            if missing:
                for job, answer in zip(missing,generate(writer,[j[3] for j in missing],"en")):
                    save_json(job[4],dict(text=answer))
            for text,a,b,part,path,author,group in batch:
                change=json.loads(path.read_text("utf8"))["text"]
                if not acceptable(part,change) or change.casefold()==part.casefold():
                    continue
                new = text[:a]+change+text[b:]
                if text_key(new) in seen or detect_language(new)!="en":
                    continue
                seen.add(text_key(new))
                for label in (0,1):
                    records.append(dict(source="Humanual-Email paired",group=group,author=author,split=split,
                                        label=label,text=new if label else text,language="en",
                                        spans=[[a,a+len(change)]] if label else []))
                count+=1
                if count==limit:
                    break
            if count==limit:
                break
        print(split,count,flush=True)
        if count<30:
            raise ValueError("insufficient groups")
    for field in ("author","group"):
        splits={}
        for r in records:
            assert splits.setdefault(r[field],r["split"])==r["split"]
    file = output/"annotations.jsonl"
    file.write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in records),encoding="utf8")
    save_json(output/"manifest.json",dict(source="snap-stanford/humanual-email train only",
              revision=json.loads((SOURCE/"source.json").read_text("utf8"))["revision"],
              author_disjoint=True,thread_disjoint=True,excluded_official_val_test_threads=True,
              examples=dict(Counter(r["split"] for r in records)),
              authors={s:len({r["author"] for r in records if r["split"]==s}) for s in jobs},
              generator=MODEL,model_revision=writer.revision,manual_review=False,
              annotations_sha256=digest(file.read_bytes())))


if __name__=="__main__":
    import argparse
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--cache",type=Path,required=True)
    args=cli.parse_args()
    if (BASE/"business/manifest.json").exists():
        raise FileExistsError("already prepared")
    prepare(args.cache)
