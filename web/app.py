"""
принимает письма eml и архив zip, возвращает отчёт анализа в json.
браузерная форма открывается на той же странице, что и api.
"""

import argparse
import os
import sys
from functools import lru_cache, partial
from pathlib import Path
from zipfile import BadZipFile

from flask import Flask, jsonify, render_template, request


BASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE_DIR / "analysis"))

from email_analyze import analyze_email_from_bytes, load_models
from email_inputs import MAX_EMAIL_SIZE, MAX_ZIP_SIZE, analyze_input, zip_emails
from mail_context import group_templates
from model_utils import print_error


MAX_FILES = 40
app = Flask(__name__)
app.config.update(MAX_CONTENT_LENGTH=MAX_ZIP_SIZE + 1024**2, MAX_FORM_PARTS=MAX_FILES + 1)
app.json.ensure_ascii = False


@lru_cache(maxsize=1)
def analyzer():
    model_dir = Path(os.environ.get("ANALYSIS_MODELS", BASE_DIR / "models"))
    images, boosting = load_models(model_dir)
    return partial(analyze_email_from_bytes, image_model=images, boosting_model=boosting,
                   include_neural=os.environ.get("ANALYSIS_NEURAL") == "1",
                   include_learned=os.environ.get("ANALYSIS_NEURAL") == "1", model_root=model_dir)


@app.get("/health")
def health():
    try:
        analyzer()
    except (OSError, ValueError, KeyError, ImportError, RuntimeError):
        return jsonify(status="model_error"), 503
    return jsonify(status="ok")


@app.get("/")
def index():
    return render_template("index.html", max_files=MAX_FILES, max_email_size=MAX_EMAIL_SIZE,
                           max_zip_size=MAX_ZIP_SIZE)


@app.errorhandler(413)
def too_large(_):
    return jsonify(error="слишком большой запрос"), 413


@app.post("/api/analyze")
def analyze():
    uploads = [file for file in request.files.getlist("files") if file.filename]
    if not uploads or len(uploads) > MAX_FILES:
        return jsonify(error=f"выбери от 1 до {MAX_FILES} писем или один zip"), 400
    names = [file.filename.replace("\\", "/").rsplit("/", 1)[-1] for file in uploads]
    suffixes = [Path(name).suffix.lower() for name in names]
    if ".zip" in suffixes and len(uploads) != 1:
        return jsonify(error="загружай zip отдельно от писем и других архивов"), 400
    if not set(suffixes) & {".eml", ".zip"}:
        return jsonify(error="поддерживаются файлы eml и zip"), 400
    try:
        run = partial(analyzer(), include_body=request.args.get("include_body") == "1")
    except (OSError, ValueError, TypeError, KeyError, ImportError, RuntimeError) as error:
        print_error(error)
        return jsonify(error="не удалось загрузить модели анализа"), 503
    if suffixes == [".zip"]:
        try:
            if uploads[0].stream.seek(0, 2) > MAX_ZIP_SIZE:
                return jsonify(error="архив превышает 64 МиБ"), 413
            uploads[0].stream.seek(0)
            results = zip_emails(uploads[0].stream, run)
        except (BadZipFile, OSError, ValueError) as error:
            return jsonify(error=str(error)), 400
    else:
        results = []
        for file, name, suffix in zip(uploads, names, suffixes):
            if suffix == ".eml":
                results.append(analyze_input(name, file.stream.read(MAX_EMAIL_SIZE + 1), run))
            else:
                results.append(dict(file=name, status="parse_error", error="ожидается файл eml"))
    group_templates(results)
    done = sum(result["status"] == "ok" for result in results)
    return jsonify(total=len(results), analyzed=done, errors=len(results) - done, results=results), 200 if done else 422


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--port", type=int, default=8000)
    args = cli.parse_args()
    app.run(host="127.0.0.1", port=args.port)
