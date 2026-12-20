"""сбор старых писем без правок для контрольной выборки вне всех парных разбиений."""
from pathlib import Path
import json
import random
from prepare_mail_pairs import ROOT, SEED, candidates, fetch_archive, normalize, seen_ids, digest, save_json
from parser import EmailParser


def main():
    folder = ROOT / "datasets/stage3"
    known = seen_ids(True)
    for line in (folder / "june/annotations.jsonl").read_text(encoding="utf8").splitlines():
        r = json.loads(line)
        s = EmailParser().parse_from_bytes((folder/"june"/r["file"]).read_bytes()).text_plain
        known.update([r["group_id"], r["source_sha256"], digest(normalize(s).casefold())])
    selected = []
    for lang in ("ru", "en"):
        sources = [fetch_archive(lang, m, folder/"raw") for m in
                   ("2009-July", "2009-August", "2009-September", "2009-December")]
        rows = candidates(lang, sources)
        random.Random(SEED).shuffle(rows)
        count = 0
        for r in rows:
            text = normalize(r["text"])
            keys = {r["group"], r["source_sha256"], digest(text.casefold())}
            if keys & known or len(text.split()) > 180:
                continue
            known.update(keys)
            selected.append(dict(text=text, group_id=r["group"], source_sha256=r["source_sha256"],
                                 source=r["source"], language=lang, ai_label=0, split="calibration"))
            count += 1
            if count == 300:
                break
        print(lang, count, flush=True)
        if count < 60:
            raise ValueError("insufficient negative controls")
    save_json(folder/"controls.json", selected)


if __name__ == "__main__":
    main()
