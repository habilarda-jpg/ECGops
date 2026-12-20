# syntax=docker/dockerfile:1
# Training image (M3): runs `train` (one BaselineCNN member of the OMI ensemble). Arguments
# after the image name are Hydra overrides. Data and the package are mounted, never baked in;
# the trained weights go to the mounted models/ folder.
# Build and run from the repo root (PowerShell):
#   docker build -f dockerfiles/train.dockerfile -t ecgops-train:latest `
#     --build-arg GIT_COMMIT=$(git rev-parse HEAD) --build-arg GIT_BRANCH=$(git branch --show-current) .
#   docker run --rm --memory=1g `
#     -v "${PWD}\data\raw\chongqing:/app/data/raw/chongqing:ro" `
#     -v "${PWD}\artifacts\omi_package:/app/artifacts/omi_package:ro" `
#     -v "${PWD}\models:/app/models" `
#     ecgops-train:latest training.epochs=1 training.limit=64 tracking.mlflow.enabled=false
# With MLflow: --network ecgops_default and tracking.mlflow.tracking_uri=http://mlflow:5000.

# ---- builder: install the locked dependencies with uv, then strip what is never imported ----
FROM python:3.12-slim AS builder
COPY --from=ghcr.io/astral-sh/uv:0.12.19 /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=0 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never
WORKDIR /app

# Same list as evaluate.dockerfile (see the comments there), except sympy/mpmath: the
# torch.optim optimizers import torch._dynamo, which needs sympy. torch is the CPU-only wheel.
ARG SKIP_PACKAGES="--no-install-package networkx --no-install-package pyarrow \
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
    uv sync --frozen --no-default-groups --no-install-project $SKIP_PACKAGES
COPY src/ src/
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-default-groups --no-editable $SKIP_PACKAGES

RUN cd .venv/lib/python3.12/site-packages \
    && rm -rf torch/include torch/share/cmake \
    && find . -depth -type d \( -name tests -o -name __pycache__ \) -exec rm -rf {} + \
    && cd /app && PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -c \
    "import torch, mlflow, ecgops.train; torch.optim.Adam([torch.nn.Parameter(torch.zeros(1))]); \
print('torch', torch.__version__)"

# ---- runtime: a fresh slim image with only the trimmed venv and the configs ----
FROM python:3.12-slim
RUN useradd --create-home --uid 1000 appuser
WORKDIR /app
COPY --from=builder /app/.venv /app/.venv
COPY configs/ configs/
RUN mkdir -p data/raw/chongqing artifacts/omi_package models outputs \
    && chown appuser:appuser models outputs

ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    ECGOPS_ROOT=/app \
    ECGOPS_CONFIG_DIR=/app/configs \
    MLFLOW_DISABLE_AGENT_HINT=1 \
    GIT_PYTHON_REFRESH=quiet

ARG GIT_COMMIT=unknown
ARG GIT_BRANCH=unknown
ENV ECGOPS_GIT_COMMIT=$GIT_COMMIT \
    ECGOPS_GIT_BRANCH=$GIT_BRANCH

USER appuser
ENTRYPOINT ["train"]
