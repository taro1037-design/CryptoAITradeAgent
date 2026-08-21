# syntax=docker/dockerfile:1
FROM python:3.12-slim AS base

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml README.md ./
COPY core ./core
COPY data ./data
COPY research ./research
COPY ai ./ai
COPY risk ./risk
COPY execution ./execution
COPY monitoring ./monitoring
COPY storage ./storage
COPY apps ./apps
COPY configs ./configs

RUN pip install --upgrade pip && pip install -e ".[exchange]"

# Never run as root: a trading process with credentials should hold the least
# privilege that still lets it work.
RUN useradd --create-home --uid 10001 trader \
    && mkdir -p /app/storage/state /app/storage/catalog /app/storage/journal \
    && chown -R trader:trader /app
USER trader

# Paper trading is the default. Live requires an explicit environment and flag,
# and there is no image default that reaches a real exchange.
ENV TM_ENVIRONMENT=PAPER \
    LIVE_TRADING_ENABLED=false

HEALTHCHECK --interval=60s --timeout=20s --start-period=15s --retries=3 \
    CMD python -m apps.cli health || exit 1

ENTRYPOINT ["python", "-m", "apps.cli"]
CMD ["paper", "--cycles", "5"]


FROM base AS dev
USER root
RUN pip install -e ".[dev,exchange]"
USER trader
CMD ["--help"]
