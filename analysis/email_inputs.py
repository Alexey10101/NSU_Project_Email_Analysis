"""
читает отдельные письма и письма из zip без распаковки на диск.
формирует результаты по каждому файлу, сохраняя ошибки пачки отдельно.
"""

import io
import re
from email.errors import MessageError
from pathlib import PurePosixPath
from zipfile import BadZipFile, ZipFile

from model_utils import print_error


MAX_EMAIL_SIZE = 16 * 1024**2
MAX_ZIP_SIZE = 64 * 1024**2
MAX_ZIP_CONTENT = 256 * 1024**2
MAX_ZIP_FILES = 5_000
EMAIL_HEADER = re.compile(rb"[!-9;-~]+:")


def email_data(data):
    return data.removeprefix(b"\xef\xbb\xbf").lstrip(b"\r\n")


def analyze_input(name, data, analyze):
    try:
        if len(data) > MAX_EMAIL_SIZE:
            raise ValueError("письмо превышает 16 МиБ")
        data = email_data(data)
        if not EMAIL_HEADER.match(data):
            raise ValueError("не удалось найти заголовки письма eml")
        return dict(file=name, status="ok", **analyze(data))
    except (OSError, ValueError, TypeError, MessageError, RecursionError) as error:
        print_error(error, name)
        return dict(file=name, status="parse_error", error=str(error))


def zip_emails(source, analyze):
    files = []
    total_size, total_files = 0, 0

    def read(source, prefix=""):
        nonlocal total_size, total_files
        with ZipFile(source) as archive:
            for member in archive.infolist():
                if member.is_dir():
                    continue
                total_files += 1
                total_size += member.file_size
                if total_files > MAX_ZIP_FILES or total_size > MAX_ZIP_CONTENT:
                    raise ValueError("превышен размер содержимого или число файлов в архиве")
                path = member.filename.replace("\\", "/")
                name = prefix + path
                suffix = PurePosixPath(path).suffix.lower()
                if suffix not in ("", ".eml", ".zip") or (prefix and suffix == ".zip"):
                    continue
                limit = MAX_ZIP_SIZE if suffix == ".zip" else MAX_EMAIL_SIZE
                try:
                    if member.file_size > limit:
                        raise ValueError("файл превышает допустимый размер")
                    with archive.open(member) as stream:
                        data = stream.read(limit + 1)
                    if suffix == ".zip":
                        read(io.BytesIO(data), name + "/")
                    elif suffix == ".eml" or EMAIL_HEADER.match(email_data(data)):
                        files.append(analyze_input(name, data, analyze))
                except (BadZipFile, NotImplementedError, OSError, RuntimeError, ValueError) as error:
                    print_error(error, name)
                    files.append(dict(file=name, status="parse_error", error=str(error)))
                    if total_files > MAX_ZIP_FILES or total_size > MAX_ZIP_CONTENT:
                        raise

    read(source)
    if not files:
        raise ValueError("в архиве нет писем eml")
    return files
