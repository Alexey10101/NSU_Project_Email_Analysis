FROM python:3.12-slim-bookworm AS source

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HF_HOME=/home/app/.cache/huggingface
WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --gid 10001 app \
    && useradd --uid 10001 --gid 10001 --create-home app \
    && mkdir -p /home/app/.cache/huggingface /output \
    && chown -R app:app /home/app/.cache /output

COPY pyproject.toml README.md ./
COPY analysis/ analysis/
COPY models/ models/
COPY web/ web/

RUN python -m pip install --no-cache-dir --upgrade "pip>=25.1" \
    && python -m pip install --no-cache-dir ".[web]" \
    && python -m pip check

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)"
CMD ["waitress-serve", "--listen=0.0.0.0:8000", "--threads=2", "--max-request-body-size=68157440", "web.app:app"]

FROM source AS gpu
ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cu128
RUN python -m pip install --no-cache-dir torch torchvision --index-url ${TORCH_INDEX_URL} \
    && python -m pip install --no-cache-dir ".[web,neural,vision]" \
    && python -m pip check
USER app

FROM source AS cpu
USER app
