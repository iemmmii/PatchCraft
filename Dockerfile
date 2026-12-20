FROM python:3.12-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MSWEA_SILENT_STARTUP=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Install minimal system dependencies + Docker CLI for attaching to CraftRuntime Warm Pool containers
RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    ca-certificates \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml README.md LICENSE.md ./
COPY contracts ./contracts
COPY src ./src

RUN pip install --upgrade pip \
    && pip install --no-cache-dir ".[treesitter]" redis jsonschema

RUN useradd --create-home --shell /bin/bash patchcraft \
    && chown -R patchcraft:patchcraft /app
USER patchcraft

ENV PATCHCRAFT_REDIS_URL=redis://redis:6379/0 \
    PATCHCRAFT_CONTROL_PLANE_URL=http://craft-runtime:8080 \
    PATCHCRAFT_CONSUMER_NAME=patchcraft-worker-1

ENTRYPOINT ["patchcraft"]
CMD ["worker"]
