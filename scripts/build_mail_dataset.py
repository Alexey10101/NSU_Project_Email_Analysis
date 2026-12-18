"""
готовит парные письма на нескольких языках из исторических публичных рассылок.
оригинал сохраняется отдельно от частичной правки локальной языковой модели.
архивы небольших месяцев скачиваются только по явному --fetch.
"""

import argparse
import gzip
import hashlib
import json
import mailbox
import random
import re
import sys
import tempfile
from collections import Counter
from email import policy
from email.message import EmailMessage
from pathlib import Path
from urllib.request import urlopen

BASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE_DIR / "analysis"))
from model_utils import save_json
from mail_context import language as detect_language
from parser import EmailParser
from local_writer import DEFAULT_MODEL, LocalWriter


ARCHIVES = {"ru": "ubuntu-ru", "en": "ubuntu-users", "fr": "ubuntu-fr", "es": "ubuntu-es",
            "de": "ubuntu-de", "nl": "ubuntu-nl", "it": "ubuntu-it", "ja": "ubuntu-jp"}
MONTHS = ("2009-September", "2009-October", "2009-November")
ROOT = BASE_DIR / "datasets/Multilingual"


def digest(value):
    return hashlib.sha256(value.encode("utf-8") if isinstance(value, str) else value).hexdigest()


def scrub(text):
    text = re.sub(r"https?://\S+|www\.\S+", "[link]", text, flags=re.I)
    return re.sub(r"[\w.+-]+@[\w.-]+\.[a-z]{2,}", "[email]", text, flags=re.I)


def usable_language(text, language):
    letters = [letter for letter in text if letter.isalpha()]
    if not letters:
        return False
    cyrillic = sum("а" <= letter.casefold() <= "я" or letter.casefold() == "ё" for letter in letters) / len(letters)
    return cyrillic > .5 if language == "ru" else cyrillic < .05


def excerpt(text, language=None):
    if language == "ja":
        for match in re.finditer(r"[^。\n！？]{15,80}[。！？]", text):
            if len(re.findall("[ぁ-んァ-ン一-龯]", match.group())) >= 12 and not re.search(r"\[|[<>]|https?://", match.group()):
                return *match.span(), match.group()
        return None
    for line in re.finditer(r"[^\n]+", text):
        words = list(re.finditer(r"\S+", line.group()))
        for index in range(0, len(words) - 7, 10):
            a = line.start() + words[index].start()
            b = line.start() + words[min(index + 19, len(words) - 1)].end()
            value = text[a:b]
            if len(re.findall(r"[^\W\d_]+", value)) >= 8 and not re.search(r"\[|\]|[<>]|\broot\b|https?://", value):
                return a, b, value
    return None


def make_mail(subject, text):
    message = EmailMessage()
    message["Subject"] = scrub(subject)[:200]
    message["From"] = "sender@example.invalid"
    message["To"] = "recipient@example.invalid"
    message.set_content(text)
    return message.as_bytes(policy=policy.SMTP)


def fetch_archive(language, month, folder):
    if language not in ARCHIVES or not re.fullmatch(r"20(?:0[5-9]|1\d)-[A-Za-z]+", month):
        raise ValueError("допустимы только исторические месяцы до 2020 года")
    url = f"https://lists.ubuntu.com/archives/{ARCHIVES[language]}/{month}.txt.gz"
    target = folder / language / f"{month}.mbox"
    if target.is_file():
        return target, url
    target.parent.mkdir(parents=True, exist_ok=True)
    with urlopen(url, timeout=60) as response:
        if not response.geturl().startswith("https://lists.ubuntu.com/"):
            raise ValueError("архив перенаправлен на другой сайт")
        raw = response.read(10 * 1024**2 + 1)
    if len(raw) > 10 * 1024**2:
        raise ValueError("месячный архив превышает лимит")
    import io
    with gzip.GzipFile(fileobj=io.BytesIO(raw)) as file:
        data = file.read(100 * 1024**2 + 1)
    if len(data) > 100 * 1024**2:
        raise ValueError("распакованный архив превышает лимит")
    target.write_bytes(data)
    return target, url


def archive_message(raw, language):
    # в старых текстовых архивах Ubuntu утрачены MIME-заголовки, иногда встречаются смешанные кодировки
    head, sep, body = raw.partition(b"\n\n")
    if not sep or re.search(br"(?im)^content-(?:type|transfer-encoding):", head):
        return raw
    fallback = {"ru": "koi8-r", "ja": "euc_jp"}.get(language, "cp1252")
    lines = []
    for line in body.split(b"\n"):
        try:
            lines.append(line.decode("utf-8"))
        except UnicodeDecodeError:
            lines.append(line.decode(fallback))
    return head + sep + "\n".join(lines).encode("utf-8")


def candidates(language, files):
    parser = EmailParser()
    seen, records = set(), []
    for path, url in files:
        box = mailbox.mbox(str(path), create=False)
        try:
            for key in box.keys():
                try:
                    raw = box.get_bytes(key, from_=False)
                    parsed = parser.parse_from_bytes(archive_message(raw, language))
                    subject = re.sub(r"^(?:(?:re|fw|fwd|aw):\s*)+", "", parsed.subject or "", flags=re.I).strip()
                    if not subject or "\n" in subject or "\r" in subject:
                        continue
                    text = parsed.text_plain or parsed.extracted_text_from_html
                    text = re.split(r"(?m)^-{8,} [^\n]* -{8,}$", text, maxsplit=1)[0]
                    if language == "ru":
                        text = "\n".join(line for line in text.splitlines() if len(re.findall("[─-╿]", line)) < 3)
                    text = scrub("\n".join(line for line in text.splitlines() if not line.lstrip().startswith(">"))).strip()
                    size_ok = 60 <= len(text) <= 1500 if language == "ja" else 20 <= len(text.split()) <= 350
                    if not size_ok or not usable_language(text, language) or excerpt(text, language) is None:
                        continue
                    if detect_language(text) != language:
                        continue
                    group = digest(language + ":" + re.sub(r"\s+", " ", subject).casefold())
                    if group in seen:
                        continue
                    seen.add(group)
                    records.append(dict(subject=subject, text=text, group=group, source=url, source_sha256=digest(raw)))
                except (OSError, ValueError, TypeError, UnicodeError):
                    continue
        finally:
            box.close()
    return records


def create_pairs(sources, output, writer, limit=100, seed=42):
    output = Path(output)
    if output.exists():
        raise ValueError("выходная папка уже существует")
    output.parent.mkdir(parents=True, exist_ok=True)
    cache = output.parent / "generation_cache"
    cache.mkdir(exist_ok=True)
    groups = []
    for language, files in sources.items():
        rows = candidates(language, files)
        random.Random(seed).shuffle(rows)
        ready = []
        for row in rows[:limit * 5]:
            a, b, original = excerpt(row["text"], language)
            key = digest(f"{writer.name}:{writer.revision}:{row['source_sha256']}:{a}:{b}:{digest(original)}:mail-v2")
            try:
                cached = cache / (key + ".json")
                if cached.is_file():
                    changed = json.loads(cached.read_text(encoding="utf-8"))["text"]
                else:
                    changed = writer.rewrite(original)
                    save_json(cached, {"text": changed})
                if not usable_language(changed, language) or re.sub(r"\s+", " ", changed).strip().casefold() == re.sub(r"\s+", " ", original).strip().casefold():
                    continue
                edited = row["text"][:a] + changed + row["text"][b:]
                if detect_language(edited) != language:
                    continue
                row.update(edited=edited,
                           spans=[dict(zone="body", start=a, end=a + len(changed))])
                ready.append(row)
                print(f"{language}: {len(ready)}/{limit} групп", flush=True)
                if len(ready) == limit:
                    break
            except (OSError, ValueError):
                continue
        if len(ready) < 7:
            raise ValueError(f"слишком мало проверяемых пар на {language}: {len(ready)}")
        for index, row in enumerate(ready):
            count = len(ready)
            split = "train" if index < int(count * .7) else "validation" if index < int(count * .85) else "test"
            groups.append((language, split, row))
    if len(groups) < 20:
        raise ValueError("нужно хотя бы 20 групп")
    save_pairs(groups, output, writer, seed)


def save_pairs(groups, output, writer, seed):
    with tempfile.TemporaryDirectory(dir=output.parent) as temporary:
        stage = Path(temporary) / "data"
        stage.mkdir()
        for split in ("train", "validation", "test"):
            for category in ("human", "edited"):
                (stage / split / category).mkdir(parents=True)
        counts = Counter()
        with (stage / "annotations.jsonl").open("w", encoding="utf-8") as file:
            for index, (language, split, row) in enumerate(groups, 1):
                for category, key, label in (("human", "text", 0), ("edited", "edited", 1)):
                    relative = f"{split}/{category}/sample_{index:06d}.eml"
                    raw = make_mail(row["subject"], row[key])
                    (stage / relative).write_bytes(raw)
                    parsed = EmailParser().parse_from_bytes(raw)
                    if parsed.text_plain.replace("\r\n", "\n") != row[key]:
                        raise ValueError("MIME-разметка не совпала с текстом")
                    # parser сохраняет CRLF, поэтому переносы также входят в символьную разметку.
                    spans = [{**span, "start": len(row[key][:span["start"]].replace("\n", "\r\n")),
                              "end": len(row[key][:span["end"]].replace("\n", "\r\n"))}
                             for span in row["spans"]] if label and "\r\n" in parsed.text_plain else row["spans"] if label else []
                    annotation = dict(file=relative, group_id=row["group"], split=split, ai_label=label,
                                       language=language, generator=row.get("generator", writer.name) if label else None, source=row["source"],
                                       source_sha256=row["source_sha256"], email_type="historical_mailing_list",
                                       generation_method="partial_text_rewrite" if label else "sanitized_original", generated_spans=spans)
                    file.write(json.dumps(annotation, ensure_ascii=False) + "\n")
                    counts[f"{language}/{split}"] += 1
        save_json(stage / "manifest.json", dict(groups=len(groups), emails=dict(counts), model=writer.name,
                  model_revision=writer.revision, seed=seed, validated_manually=False,
                  annotations_sha256=digest((stage / "annotations.jsonl").read_bytes()),
                  note="историческая публичная переписка, заменены адреса и ссылки; содержание правок требует проверки"))
        stage.rename(output)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--languages", nargs="+", choices=tuple(ARCHIVES), default=["ru", "en"])
    cli.add_argument("--months", nargs="+", default=list(MONTHS))
    cli.add_argument("--source", type=Path, default=ROOT / "source")
    cli.add_argument("--output", type=Path, default=ROOT / "data")
    cli.add_argument("--fetch", action="store_true")
    cli.add_argument("--sources-only", action="store_true")
    cli.add_argument("--limit", type=int, default=250, help="групп на язык")
    cli.add_argument("--model", default=DEFAULT_MODEL)
    cli.add_argument("--allow-download", action="store_true")
    args = cli.parse_args()
    sources = {}
    for language in args.languages:
        sources[language] = []
        for month in args.months:
            if args.fetch:
                sources[language].append(fetch_archive(language, month, args.source))
            else:
                path = args.source / language / f"{month}.mbox"
                if path.is_file():
                    sources[language].append((path, f"https://lists.ubuntu.com/archives/{ARCHIVES[language]}/{month}.txt.gz"))
    if args.sources_only:
        print({lang: len(candidates(lang, files)) for lang, files in sources.items()})
    else:
        create_pairs(sources, args.output, LocalWriter(args.model, local_only=not args.allow_download), args.limit)
