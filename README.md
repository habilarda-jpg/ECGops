# ECGops

[![tests](https://github.com/habilarda-jpg/ECGops/actions/workflows/tests.yml/badge.svg?branch=feature/sprint-a)](https://github.com/habilarda-jpg/ECGops/actions/workflows/tests.yml?query=branch%3Afeature%2Fsprint-a)
[![lint](https://github.com/habilarda-jpg/ECGops/actions/workflows/lint.yml/badge.svg?branch=feature/sprint-a)](https://github.com/habilarda-jpg/ECGops/actions/workflows/lint.yml?query=branch%3Afeature%2Fsprint-a)
[![docker](https://github.com/habilarda-jpg/ECGops/actions/workflows/docker.yml/badge.svg?branch=feature/sprint-a)](https://github.com/habilarda-jpg/ECGops/actions/workflows/docker.yml?query=branch%3Afeature%2Fsprint-a)

MLOps course project: detecting abnormal heartbeats from ECG signals (PTBDB) with a
VGG-style 1D CNN, tracked in MLflow, configured with Hydra and packaged in Docker.

> The badges show `feature/sprint-a` for now. After merging to `main`, replace
> `branch=feature/sprint-a` with `branch=main` and `branch%3Afeature%2Fsprint-a` with
> `branch%3Amain` in the three badge lines.

## Quick start / Try it

```bash
git clone https://github.com/habilarda-jpg/ECGops.git
cd ECGops
uv sync
uv run predict input=samples/example_beats.csv plot=true
```

This classifies the 10 example heartbeats in `samples/` and prints a table like:

```
 beat true_label  abnormal_probability prediction  correct
    1   abnormal                0.9995   abnormal     True
    2     normal                0.0049     normal     True
  ...
Accuracy: 100.0% (10/10 correct)
```

It also writes `reports/predictions.csv` and, with `plot=true`, a grid of the waveforms in
`reports/figures/example_beats.png`. Other variants:

```bash
uv run predict input=samples/example_beats_unlabeled.csv   # no labels: no accuracy
uv run predict input=my_beats.csv evaluation.threshold=0.3 # your own CSV, other threshold
uv run predict model_source=mlflow model_version=8         # registry model (MLflow running)
uv run make-samples                                        # regenerate samples/ (needs data)
```

**You need a trained checkpoint first.** The weights are not in git. Either run
`uv run train` (needs the data: `uv run dvc pull`, then it writes `models/ecg_vgg1d.pt`),
or use version 8 from the MLflow registry with `model_source=mlflow` (start Docker and run
`docker compose up -d mlflow` first; see [Loading a registered model](#loading-a-registered-model)).

**Input format.** The model expects *pre-segmented heartbeats*: one beat per CSV row,
187 samples at 125 Hz (1.5 s, zero-padded at the end), scaled to [0, 1], optionally followed
by the label (0 = normal, 1 = abnormal), with no header. This is the PTBDB format. It does
not accept raw ECG recordings; anything else is rejected with a clear error. The sample
beats come from the test split only, so the model never saw them during training.

The prediction code lives in `src/ecgops/inference.py` (`load_model`, `read_beats`,
`predict`); the CLI, the API and the web page below all use those same functions, so they
give identical answers.

## API and web page (M7, M8)

```bash
uv sync                      # fastapi, uvicorn, prometheus-client: the default `serving` group
uv run serve                 # http://127.0.0.1:8000 (ECGOPS_API_PORT=8080 to change)
```

Or in Docker, alone (no other service needed): `docker compose up -d --build api`.
The weights are mounted read-only from `artifacts/omi_package` (`dvc pull` first).

Open <http://127.0.0.1:8000>:

- **Load an ECG**: drop a `.med` median beat (12,000 bytes, 500 samples x 12 leads, int16
  microvolts) or pick one of the 3 TEST_INT examples in `samples/` (STEMI-type OMI,
  NSTEMI-type OMI, no OMI). A progress bar with a percentage follows the reading, upload and
  analysis.
- **Assessment**: P(OMI) as a percentage on a 0-100 % scale with the threshold marked, and
  the decision: "Findings suggest acute coronary occlusion (OMI): consider urgent
  angiography" or "No OMI pattern detected: continue standard evaluation". The result
  supports the clinician's judgment; it does not replace it.
- **Decision mode**: *Standard (W4)*, threshold 1/(1+4) = 20.0 %, or *High sensitivity (W8)*,
  1/(1+8) = 11.1 %. The switch only changes which decision is shown (the API returns both).
  The NSTEMI example (P 15.6 %) is the case where the two modes disagree.
- **12-lead median beat**: leads I-V6 in the standard 3 x 4 layout on one amplitude scale.
- **Light / Dark / System** theme toggle in the top bar (remembered in the browser).

Endpoints (Swagger at <http://127.0.0.1:8000/docs>):

| Endpoint | |
|---|---|
| `GET /health` | status, ensemble members, weights and thresholds, input format |
| `POST /predict` | multipart field `file` (one `.med`), optional `?weight=W8` -> P(OMI), the decision at every weight, the threshold used, latency in ms |
| `POST /predict/batch` | multipart field `files` (up to `api.max_batch_files` = 32) |
| `GET /samples`, `GET /samples/{file}` | the example ECGs |
| `GET /metrics` | Prometheus: `ecgops_api_requests_total`, `ecgops_api_request_latency_seconds`, `ecgops_api_inference_latency_seconds`, `ecgops_api_predictions_total`, `ecgops_api_omi_decisions_total{weight}`, `ecgops_api_errors_total` |

Wrong input gets a clear 4xx: not `.med` -> 415, empty -> 400, wrong size -> 422 (with the
expected byte count), unknown weight -> 422, too many batch files -> 413.

**Monitoring.** Every prediction is appended to `logs/predictions.jsonl` (gitignored): time,
file name, P(OMI), the decisions, latency and per-lead input statistics (mean, std, min,
max in mV), never the signal. `uv run python scripts/drift_report.py` compares those
statistics and the P(OMI) distribution with TEST_INT (Kolmogorov-Smirnov per feature,
Bonferroni) and writes `reports/drift_report.md`. Prometheus scrapes `api:8000` (job
`ecg-api` in `infra/prometheus/prometheus.yml`).

**Load test.** `uv sync --group load`, start only the API, then
`uv run --group load locust -f locustfile.py --host http://localhost:8000 --headless -u 10 -r 2 -t 2m --csv reports/load_test/locust`.
Results: `reports/load_test.md`.

## Layout

```
├── .github/workflows/         # CI: tests.yml, lint.yml, docker.yml
├── configs/                   # Hydra configs
├── data/
│   ├── raw/                   # PTBDB CSVs (tracked with DVC, not git)
│   └── processed/
├── dockerfiles/
│   ├── evaluate.dockerfile    # slim image that runs `evaluate`
│   ├── mlflow.dockerfile      # MLflow tracking server image
│   └── train.dockerfile       # image that runs `train`
├── infra/
│   ├── grafana/               # Grafana provisioning (Prometheus datasource)
│   └── prometheus/            # Prometheus scrape config
├── models/                    # trained weights (git-ignored)
├── notebooks/                 # exploration
├── reports/figures/           # generated plots
├── samples/                   # example test-split beats (10 + a 500-beat demo file)
├── src/ecgops/
│   ├── data.py                # loading, preprocessing, validation
│   ├── model.py               # PyTorch model
│   ├── train.py               # training entrypoint (`uv run train`)
│   ├── evaluate.py            # evaluation entrypoint (`uv run evaluate`)
│   ├── inference.py           # reusable load_model / read_beats / predict
│   ├── predict.py             # `uv run predict`: CSV of beats -> table, CSV, figure
│   ├── api.py                 # FastAPI service + web page (`uv run serve`)
│   ├── web/                   # index.html, app.js, style.css (no build step)
│   ├── monitoring.py          # prediction log + Prometheus metrics (M8)
│   ├── profiling.py           # torch.profiler snapshot of one epoch
│   ├── tracking.py            # MLflow / W&B experiment tracker
│   └── utils.py               # paths, seeding, git info, logging
├── tests/                     # pytest, one file per area (+ conftest.py fixtures)
├── docker-compose.yml         # local MLflow (PostgreSQL + MinIO), Prometheus, Grafana
├── pyproject.toml
└── uv.lock
```

## Setup

Requires [uv](https://docs.astral.sh/uv/). Python 3.12 is pinned in `.python-version`
(the package supports 3.12 and 3.13).

```bash
uv sync                      # create .venv, install ecgops (editable) + dev tools + serving
uv run pre-commit install    # run the pre-commit hooks on every commit
uv run pytest                # run tests
uv run ruff check .          # lint
uv run train                 # training entrypoint
```

`dev` and `serving` (fastapi, uvicorn) are default groups (`[tool.uv] default-groups`);
the other groups are optional:

```bash
uv sync --group tuning       # optuna
uv sync --group monitoring   # evidently, great-expectations, prometheus-client
uv sync --all-groups         # everything
```

On Linux (CI, Docker) torch comes from the CPU-only PyTorch index.

## Training and evaluation

```bash
uv run prepare-data                              # raw CSVs -> data/processed/*.npz
uv run train                                     # Hydra config from configs/
uv run train training.epochs=3 training.lr=5e-4  # override any setting
uv run evaluate                                  # reports/metrics.json + confusion matrix
uv run make-samples                              # 10 test beats -> samples/*.csv
uv run predict input=samples/example_beats.csv   # try the model on a CSV of beats
```

Re-run a past run with its exact config (every run saves it under `outputs/<date>/<time>/.hydra/`):

```bash
uv run train --config-path "$PWD/outputs/2026-10-31/18-12-34/.hydra" --config-name config
```

## Docker (PowerShell, from the repo root)

Two CPU-only images: `train` and `evaluate`. The Chongqing data and the OMI package are
mounted read-only and are not baked into the images. Keep runs at `--memory=1g` and a
batch size of 32 or less on a small machine.

```powershell
docker build -f dockerfiles/evaluate.dockerfile -t ecgops-evaluate:latest .
docker run --rm --memory=1g `
  -v "${PWD}\data\raw\chongqing:/app/data/raw/chongqing:ro" `
  -v "${PWD}\artifacts\omi_package:/app/artifacts/omi_package:ro" `
  -v "${PWD}\reports:/app/reports" `
  ecgops-evaluate:latest inference.batch_size=32 tracking.mlflow.enabled=false

docker build -f dockerfiles/train.dockerfile -t ecgops-train:latest `
  --build-arg GIT_COMMIT=$(git rev-parse HEAD) --build-arg GIT_BRANCH=$(git branch --show-current) .
docker run --rm --memory=1g `
  -v "${PWD}\data\raw\chongqing:/app/data/raw/chongqing:ro" `
  -v "${PWD}\artifacts\omi_package:/app/artifacts/omi_package:ro" `
  -v "${PWD}\models:/app/models" `
  ecgops-train:latest training.epochs=1 training.limit=64 tracking.mlflow.enabled=false
```

To track the run, start the MLflow stack with `docker compose up -d postgres minio minio-init mlflow`.
Then add `--network ecgops_default` and `tracking.mlflow.tracking_uri=http://mlflow:5000`.
CI (`docker.yml`) only builds the images: it has no data to run them with.

## MLflow: runs and the registered model

- `uv run evaluate` logs a run named `evaluate` with these parts. Its params are the config
  plus the device and the members. Its metrics are TEST_INT AUC, the W4/W8 metrics, the
  platform calls, the decision differences and the max |dp|. Its artifacts are the
  `verification/omi_verification.json` report and the `platform/` probabilities and
  submissions. When every check passes, it also registers the pyfunc ensemble as
  **`ecg-omi-ensemble`**. The model is the 3 state_dicts plus `model_card.json`. Its input
  is `float32 (N, 12, 500)` in mV and its output is `float32 (N,)` = P(OMI). It includes a
  signature and a 3-ECG input example.
- `uv run research-summary` logs the package's research results (`reference/`:
  final_config.json, platform_exp.json, exp_summary.csv) as the run `research-summary`.
- `uv run registry-check` loads `models:/ecg-omi-ensemble/latest` from the registry and
  scores TEST_INT in batches. It expects AUC 0.8800 and exits with 1 if the AUC differs.

```powershell
$env:MLFLOW_ENABLE_PROXY_MULTIPART_DOWNLOAD = "false"
uv run python -c "import mlflow, numpy as np; mlflow.set_tracking_uri('http://localhost:5000'); m = mlflow.pyfunc.load_model('models:/ecg-omi-ensemble/latest'); print(m.predict(np.zeros((2, 12, 500), np.float32)))"
```

`MLFLOW_ENABLE_PROXY_MULTIPART_DOWNLOAD=false` is needed on the host (`registry-check` sets
it itself). Without it, MLflow downloads artifacts through presigned MinIO URLs. Those URLs
use the compose-internal hostname `minio:9000`, which only resolves inside the Docker network.

## Profiling

See [reports/profiling.md](reports/profiling.md).

```bash
uv run python -m cProfile -o reports/profiling/train.prof -m ecgops.train training.epochs=2
uv run snakeviz reports/profiling/train.prof      # interactive view in the browser
uv run python -m ecgops.profiling                 # torch.profiler: one epoch by phase
```

## Tests and coverage

```bash
uv run pytest --cov --cov-report=term-missing   # coverage of the ecgops package only
```

Tests use synthetic data and `tmp_path` only: no `data/raw`, DVC or MLflow server is needed.
`tests/test_training.py` trains a tiny model for one epoch with MLflow disabled, then
evaluates the checkpoint.

## CI (GitHub Actions)

All three workflows run on pushes to `main`, `development`, `feature/**`, `bugfix/**`,
`release/**` and on pull requests to `main` and `development`.

| Workflow | Job name(s) | What it does |
|---|---|---|
| [`tests.yml`](.github/workflows/tests.yml) | `tests (3.12)`, `tests (3.13)` | `uv sync --frozen`, pytest with coverage (matrix over Python 3.12/3.13); coverage report uploaded as an artifact |
| [`lint.yml`](.github/workflows/lint.yml) | `lint` | `uv lock --check`, `ruff check .`, `ruff format --check .`, `mypy src` |
| [`docker.yml`](.github/workflows/docker.yml) | `docker build` | builds `train.dockerfile` and `evaluate.dockerfile` with the GitHub Actions layer cache (not pushed) and runs `--help` + an import smoke test, only when `src/`, `configs/`, `dockerfiles/`, `pyproject.toml` or `uv.lock` changed (otherwise the job passes without building) |

Pre-commit (`.pre-commit-config.yaml`) runs the same ruff checks locally plus
trailing-whitespace, end-of-file-fixer, check-yaml, check-toml, check-added-large-files
(1000 kB) and check-merge-conflict. mypy only runs in CI.

## Branching strategy

| Branch | Purpose |
|---|---|
| `main` | Always deployable. Protected: changes only arrive by pull request with green CI. |
| `development` | Integration branch; features are merged here first. |
| `feature/<name>` | New work, branched from `development` (e.g. `feature/sprint-a`). |
| `bugfix/<name>` | Fixes, branched from `development`. |
| `release/<version>` | Stabilising a release before it goes to `main`. |

Work flows `feature/*` → PR → `development` → PR → `main`. Branch protection on `main`
requires the checks `tests (3.12)`, `tests (3.13)`, `lint` and `docker build`.

## Sprint A checklist

| # | Item (module) | Status | Where |
|---|---|---|---|
| 1 | Project scaffolded from a cookiecutter template (M2) | Done, with a caveat | The layout follows the course's M2 package layout (`src/ecgops/` with `data.py`, `model.py`, `train.py`, plus `configs/`, `dockerfiles/`, `tests/`, `reports/`, `notebooks/`). It was restructured to that layout by hand (commit `b9ff30c`), not generated by running `cookiecutter`. |
| 2 | Git repository created, team has write access (M2) | Done | [github.com/habilarda-jpg/ECGops](https://github.com/habilarda-jpg/ECGops). Solo project: the owner has full write access. |
| 3 | Standard branching strategy (dev/feature/bugfix/release) (M2) | Done | `main`, `development`, `feature/sprint-a` on GitHub; workflows trigger on `feature/**`, `bugfix/**`, `release/**`; see [Branching strategy](#branching-strategy) |
| 4 | `pyproject.toml` kept in sync with actual imports (M2) | Done | `pyproject.toml` + `uv.lock`; CI runs `uv lock --check` and `uv sync --frozen`, and `tests/test_package.py` imports every module |
| 5 | Application containerized with a working Dockerfile (M3) | Done | `dockerfiles/train.dockerfile`, `dockerfiles/evaluate.dockerfile`; built and smoke-tested by `docker.yml` |
| 6 | Hardcoded hyperparameters moved into a Hydra config (M3) | Done | `configs/config.yaml`, `configs/model/vgg1d.yaml`, `configs/training/default.yaml`; `uv run train training.lr=5e-4`; `tests/test_config.py` |
| 7 | CI pipeline running on push (lint + at least one test) (M5) | Done | `.github/workflows/tests.yml` and `lint.yml` (plus `docker.yml`) |
| 8 | Pre-commit hooks installed (M5) | Done | `.pre-commit-config.yaml`; `uv run pre-commit install`, `uv run pre-commit run --all-files` |

## Known limitations

- **Patient leakage between splits.** The PTBDB CSVs contain beats only, with no patient
  IDs, so the split is per beat. Beats from the same patient can land in both train and
  test, which makes the test scores optimistic for patients the model has never seen.
- **Pre-segmented input only.** The model expects single heartbeats already cut to 187
  samples and scaled to [0, 1], as in the dataset. It does not take a raw ECG recording;
  beat detection and segmentation would have to happen before it.
