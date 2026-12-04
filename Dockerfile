FROM python:3.12-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --gid 10001 app \
    && useradd --uid 10001 --gid 10001 --create-home app

COPY pyproject.toml .
RUN python -m pip install --no-cache-dir --upgrade "pip>=25.1" \
    && python -m pip install --no-cache-dir --group web \
    && python -m pip check

COPY analysis/ analysis/
COPY models/ models/
COPY web/ web/

USER app
EXPOSE 8000
CMD ["waitress-serve", "--listen=0.0.0.0:8000", "--threads=2", "--max-request-body-size=68157440", "web.app:app"]
