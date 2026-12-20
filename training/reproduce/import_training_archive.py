from pathlib import Path, PurePosixPath
from tempfile import NamedTemporaryFile
import collections
import hashlib
import shutil
import stat
import sys
import zipfile

archive, repo = map(Path, sys.argv[1:])
root = (repo / "datasets").resolve()
allowed = {"Кейс_1", "HTML_AI", "Multilingual", "PASTED", "GenImage"}
counts = collections.Counter()
with zipfile.ZipFile(archive) as source:
    files = []
    destinations = set()
    for entry in source.infolist():
        path = PurePosixPath(entry.filename)
        if path.is_absolute() or "\\" in entry.filename or any(p in (".", "..") or ":" in p for p in path.parts):
            raise ValueError(f"Недопустимый путь в архиве: {entry.filename!r}")
        if entry.is_dir():
            continue
        if len(path.parts) < 3 or path.parts[0] != "datasets" or path.parts[1] not in allowed:
            raise ValueError(f"Непредусмотренный путь в архиве: {entry.filename!r}")
        if stat.S_ISLNK(entry.external_attr >> 16):
            raise ValueError("В архиве есть символическая ссылка")
        destination = root.joinpath(*path.parts[1:]).resolve()
        if not destination.is_relative_to(root) or str(destination).casefold() in destinations:
            raise ValueError("Небезопасный или повторяющийся путь в архиве")
        destinations.add(str(destination).casefold())
        files.append((entry, destination, path.parts[1]))
    if not any(group == "Кейс_1" for _, _, group in files):
        raise ValueError("В архиве отсутствует Кейс_1")
    if bad := source.testzip():
        raise ValueError(f"Повреждён файл в архиве: {bad}")
    for entry, destination, group in files:
        if destination.exists():
            with destination.open("rb") as current, source.open(entry) as incoming:
                if hashlib.file_digest(current, "sha256").digest() != hashlib.file_digest(incoming, "sha256").digest():
                    raise FileExistsError(f"Локальный файл отличается от архива: {destination}")
        counts[group] += 1
    for entry, destination, _ in files:
        if destination.exists():
            continue
        destination.parent.mkdir(parents=True, exist_ok=True)
        with source.open(entry) as incoming, NamedTemporaryFile(dir=destination.parent, delete=False) as temporary:
            tmp = Path(temporary.name)
            try:
                shutil.copyfileobj(incoming, temporary)
                temporary.close()
                tmp.rename(destination)
            finally:
                temporary.close()
                tmp.unlink(missing_ok=True)
print(dict(counts))
