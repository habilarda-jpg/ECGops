# syntax=docker/dockerfile:1
# API image (M7): the FastAPI service of the OMI ensemble with the web page (src/ecgops/api.py).
# Same slim two-stage layout as evaluate.dockerfile, plus the `serving` dependency group.
# The weights (artifacts/omi_package) are mounted read-only, never baked in; the 3 example
# ECGs (samples/) and the web page (src/ecgops/web/, package data) are in the image.
# Build and run from the repo root (PowerShell):
#   docker build -f dockerfiles/api.dockerfile -t ecgops-api:latest .
#   docker run --rm --memory=1g -p 8000:8000 `
#     -v "${PWD}\artifacts\omi_package:/app/artifacts/omi_package:ro" `
#     -v "${PWD}\logs:/app/logs" `
#     ecgops-api:latest
# Or with compose: docker compose up -d api   (http://localhost:8000)

# ---- builder: install the locked dependencies with uv, then strip what is never imported ----
FROM python:3.12-slim AS builder
COPY --from=ghcr.io/astral-sh/uv:0.12.19 /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=0 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never
WORKDIR /app

# Same skip list as evaluate.dockerfile (see the comments there). torch is the CPU-only wheel.
ARG SKIP_PACKAGES="--no-install-package sympy --no-install-package mpmath \
    --no-install-package networkx --no-install-package pyarrow \
    --no-install-package matplotlib --no-install-package pillow \
    --no-install-package fonttools --no-install-package kiwisolver \
    --no-install-package contourpy --no-install-package cycler \
    --no-install-package pyparsing --no-install-package graphene \
    --no-install-package graphql-core --no-install-package graphql-relay \
    --no-install-package gunicorn --no-install-package huey \
    --no-install-package waitress --no-install-package docker \
    --no-install-package skops --no-install-package prettytable"

COPY uv.lock pyproject.toml README.md ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-default-groups --group serving --no-install-project $SKIP_PACKAGES
COPY src/ src/
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-default-groups --group serving --no-editable $SKIP_PACKAGES

# Strip development-only files, then fail the build if the app, its page or a dependency is
# missing (create_app() also composes the Hydra config, so configs/ is copied first).
COPY configs/ configs/
RUN cd .venv/lib/python3.12/site-packages \
    && rm -rf torch/include torch/share/cmake \
    && find . -depth -type d \( -name tests -o -name __pycache__ \) -exec rm -rf {} + \
    && cd /app && ECGOPS_ROOT=/app ECGOPS_CONFIG_DIR=/app/configs PYTHONDONTWRITEBYTECODE=1 \
    .venv/bin/python -c "import torch, uvicorn, ecgops.api as a; \
assert (a.WEB_DIR / 'index.html').is_file(), 'web page missing'; \
print('torch', torch.__version__)"

# ---- runtime: a fresh slim image with only the trimmed venv, configs and samples ----
FROM python:3.12-slim
RUN useradd --create-home --uid 1000 appuser
WORKDIR /app
COPY --from=builder /app/.venv /app/.venv
COPY configs/ configs/
COPY samples/ samples/
# Mount point of the package (read-only) and the prediction log folder.
RUN mkdir -p artifacts/omi_package logs && chown appuser:appuser logs

ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    ECGOPS_ROOT=/app \
    ECGOPS_CONFIG_DIR=/app/configs \
    OMP_NUM_THREADS=2

USER appuser
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=5s --start-period=180s --retries=4 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)"]
CMD ["uvicorn", "ecgops.api:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
