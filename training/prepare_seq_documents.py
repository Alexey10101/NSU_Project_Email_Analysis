"""разбиение английских текстов по документам для отдельного эксперимента с XLM-R."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import re
import sys
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"analysis"))
from model_utils import save_json

DATA = ROOT / "datasets/stage4"


def keys(text):
    words = re.findall(r"\w+", text.casefold())
    if len(words) < 30:
        return set()
    return {hashlib.sha256(" ".join(part).encode()).hexdigest() for part in
            (words, words[:8], words[:16], words[-16:], words[len(words)//2:len(words)//2+16])}


def main():
    source = DATA / "SeqXGPT"
    rows = pq.read_table(next(source.glob("train*.parquet"))).to_pylist()
    random.Random(631).shuffle(rows)
    agents = ["human","gpt2","gpt3re","gptj","gptneo","llama"]
    records, used = [], set()
    for split, limit in (("test", 150), ("validation", 100), ("train", 500)):
        domain = "document-level detection dataset" if split=="test" else "SeqXGPT-Bench"
        counts = Counter()
        for row in rows:
            agent = row["agent"]
            if row["domain"] != domain or agent not in agents or counts[agent] >= (limit if agent=="human" else limit//5):
                continue
            group = keys(row["text"])
            if not group or group & used:
                continue
            label = int(row["label"]=="ai")
            if label != int(agent != "human"):
                raise ValueError("inconsistent agent")
            used.update(group)
            counts[agent] += 1
            records.append(dict(text=row["text"], label=label, source="SeqXGPT", language="en",
                                group="seq:"+row["id"], agent=agent, split=split))
        if split=="test":
            # исключаем весь набор оценки из обучения даже при сокращении выборки.
            for row in rows:
                if row["domain"]==domain:
                    used.update(keys(row["text"]))
        print(split, counts, flush=True)
        if sum(counts.values()) != 2*limit:
            raise ValueError("unfilled quota")
    dest = DATA/"seq"
    dest.mkdir(exist_ok=True)
    file = dest/"annotations.jsonl"
    file.write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in records),encoding="utf8")
    save_json(dest/"manifest.json",dict(annotations_sha256=hashlib.sha256(file.read_bytes()).hexdigest(),
              source=json.loads((source/"source.json").read_text("utf8"))["revision"],
              counts=dict(Counter(r["split"] for r in records)), seed=631))


if __name__=="__main__":
    main()
