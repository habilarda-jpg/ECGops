# syntax=docker/dockerfile:1
# Evaluation image (M3): runs `evaluate`, the verification of the OMI ensemble against the
# research package. Data and the package are mounted at run time, never baked in.
# Build and run from the repo root (PowerShell):
#   docker build -f dockerfiles/evaluate.dockerfile -t ecgops-evaluate:latest .
#   docker run --rm --memory=1g `
#     -v "${PWD}\data\raw\chongqing:/app/data/raw/chongqing:ro" `
#     -v "${PWD}\artifacts\omi_package:/app/artifacts/omi_package:ro" `
#     -v "${PWD}\reports:/app/reports" `
#     ecgops-evaluate:latest inference.batch_size=32 tracking.mlflow.enabled=false
# With MLflow (compose stack running): add --network ecgops_default and
#   tracking.mlflow.tracking_uri=http://mlflow:5000 instead of tracking.mlflow.enabled=false.

# ---- builder: install the locked dependencies with uv, then strip what is never imported ----
FROM python:3.12-slim AS builder
COPY --from=ghcr.io/astral-sh/uv:0.12.19 /uv /usr/local/bin/uv
# No bytecode compilation: the .pyc caches add ~300 MB; Python compiles in memory instead.
ENV UV_COMPILE_BYTECODE=0 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never
WORKDIR /app

# Locked packages that evaluate/train never import (checked against uv.lock):
#   sympy, mpmath, networkx         torch.compile / symbolic shapes (torch dependency)
#   pyarrow, matplotlib (+ pillow, fonttools, kiwisolver, contourpy, cycler, pyparsing)
#                                   mlflow's Arrow / plotting integrations
#   graphene, graphql-*, gunicorn, huey, waitress, docker, skops, prettytable
#                                   mlflow tracking-server and model-serving extras
# torch itself is the CPU-only wheel (pytorch-cpu index for Linux in pyproject.toml).
# databricks-sdk must stay: `import mlflow` probes the "databricks" namespace package.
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

# Dependency layer first (cached until uv.lock / pyproject.toml change), then our package.
COPY uv.lock pyproject.toml README.md ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-default-groups --no-install-project $SKIP_PACKAGES
COPY src/ src/
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-default-groups --no-editable $SKIP_PACKAGES

# Drop files only needed for development (test suites, C++ headers and CMake files for torch
# extensions, bytecode caches), then fail the build if anything we import went missing.
RUN cd .venv/lib/python3.12/site-packages \
    && rm -rf torch/include torch/share/cmake \
    && find . -depth -type d \( -name tests -o -name __pycache__ \) -exec rm -rf {} + \
    && cd /app && PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -c \
    "import torch, mlflow.pyfunc, ecgops.evaluate, ecgops.registry, ecgops.research_summary; \
print('torch', torch.__version__, 'mlflow', mlflow.__version__)"

# ---- runtime: a fresh slim image with only the trimmed venv and the configs ----
FROM python:3.12-slim
RUN useradd --create-home --uid 1000 appuser
WORKDIR /app
COPY --from=builder /app/.venv /app/.venv
COPY configs/ configs/
# Mount points (data and package read-only) and the folders a run writes to.
RUN mkdir -p data/raw/chongqing artifacts/omi_package reports outputs \
    && chown appuser:appuser reports outputs

ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    ECGOPS_ROOT=/app \
    ECGOPS_CONFIG_DIR=/app/configs \
    MLFLOW_DISABLE_AGENT_HINT=1 \
    GIT_PYTHON_REFRESH=quiet

# Git metadata for the MLflow tags (the image has no .git folder). Last, so a new commit
# only rebuilds this tiny layer.
ARG GIT_COMMIT=unknown
ARG GIT_BRANCH=unknown
ENV ECGOPS_GIT_COMMIT=$GIT_COMMIT \
    ECGOPS_GIT_BRANCH=$GIT_BRANCH

USER appuser
ENTRYPOINT ["evaluate"]
