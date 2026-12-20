# NOTES_B2: Docker (M3), MLflow (M4), finish (session of 2026-12-20, interrupted at 01:05)

Branch `feature/chongqing-omi`. Nothing committed and nothing pushed (`dvc push` not run).

## Done (code, all files consistent)

- `dockerfiles/api.dockerfile`: deleted (the API is rebuilt in the next step).
- `dockerfiles/evaluate.dockerfile` and `dockerfiles/train.dockerfile` now share one slim
  two-stage layout: python:3.12-slim, uv 0.12.19, CPU-only torch `2.15.0+cpu` (pytorch-cpu
  index for Linux), no .pyc, and the torch headers/cmake and `tests/` folders stripped.
  `MPLCONFIGDIR` and the other PTBDB leftovers are gone. `SKIP_PACKAGES` was checked against
  uv.lock (reverse dependencies) and extended. It drops sympy/mpmath/networkx
  (torch.compile), pyarrow, the matplotlib family (pillow, fonttools, kiwisolver,
  contourpy, cycler, pyparsing) and the MLflow server/serving extras (graphene,
  graphql-core/relay, gunicorn, huey, waitress, docker, skops, prettytable). The builder
  stage imports the entry-point modules, so a missing dependency fails the build.
  `data/raw/chongqing` and `artifacts/omi_package` are mounted read-only and are not baked in.
- `.github/workflows/docker.yml`: build only. A `changes` job runs the path filter, then a
  matrix `build` job builds train and evaluate, with no `docker run`.
  **The required status check names changed** from `docker build` to
  `docker build (train)` / `docker build (evaluate)`. Update the branch protection.
- `src/ecgops/registry.py` (new):
  - `OMIEnsembleModel`, a pyfunc wrapper that loads the 3 state_dicts (strict) and returns
    P(OMI).
  - `log_ensemble_model`, which logs it with a signature `float32 (-1,12,500) -> float32
    (-1,)`, a 3-ECG TEST_INT `input_example`, pinned `pip_requirements` and the ecgops
    package in `code_paths`, and registers it as `ecg-omi-ensemble`.
  - `uv run registry-check [+version=N]` loads the model from the registry and scores
    TEST_INT in batches. It expects AUC 0.8800 and exits with 1 otherwise. It sets
    `MLFLOW_ENABLE_PROXY_MULTIPART_DOWNLOAD=false` itself.
- `src/ecgops/research_summary.py` (new): `uv run research-summary` logs reference/
  (final_config.json, platform_exp.json, exp_summary.csv) as run `research-summary`. That
  is 307 metrics, a few params and the 3 files as artifacts.
- `src/ecgops/evaluate.py`:
  - Logs params (device, members, plus the whole config) and metrics: TEST_INT AUC, all
    W4/W8 metrics, `platform_W*_called`, `platform_W*_n_differences`, `max_abs_dp` and
    `all_checks_ok`.
  - Logs the artifacts `verification/omi_verification.json` and `platform/*.csv`.
  - Logs and registers the pyfunc model only when all checks pass (config
    `tracking.mlflow.log_model` / `register_model`, both true).
  - Writes `reports/omi_verification.json` with LF line endings and a final newline, and
    the CSVs with LF.
- `src/ecgops/tracking.py`: `log_params`, `log_artifacts`, and an `artifact_path` argument
  for `log_artifact`.
- `configs/config.yaml`: `tracking.mlflow.log_model`, `tracking.mlflow.register_model`.
- `pyproject.toml`: console scripts `registry-check`, `research-summary`. Run `uv sync` to
  install them.
- `README.md`: the Docker section and a new "MLflow: runs and the registered model" section.
- `.gitattributes`: already had `* text=auto eol=lf`, so it is unchanged.

## Check results so far

| Check | Result |
|---|---|
| Local pyfunc log -> register -> load `models:/ecg-omi-ensemble/latest` (throwaway sqlite store) -> TEST_INT | AUC 0.87999774, n=461: PASS |
| research-summary parsing | 307 metrics, all names valid |
| ruff check / format (src) | PASS |
| ruff check / ruff format --check (whole repo) | PASS |
| evaluate image build | PASS: **341 MB** (was 1.66 GB). The builder-stage import check passed (`torch 2.15.0+cpu`, `mlflow 3.17.0`). |
| evaluate run in the container | NOT FINISHED. Started at 00:59 with `--memory=1g`, batch size 32 and the 3 mounts, then killed at 01:03 because of the shutdown deadline. No result yet and no output captured; reports/ is unchanged. Re-run it first next time. It was not an OOM: the run was killed by the time cap. |
| train image build + smoke run | NOT RUN (no new build after 00:50) |
| MLflow stack work | NOT RUN. The compose stack was already running at session start; it was stopped (`docker compose stop mlflow minio postgres`) before the build and left stopped. |
| mypy / pytest / pre-commit | NOT RUN (Docker was not idle) |

Known nit: when the pyfunc wrapper is imported, MLflow prints a UserWarning about the
`predict` type hint (`model_input: Any`). It is harmless because the signature is given
explicitly. It could be silenced by annotating `model_input: list[Any]` or by dropping
the hint, but mypy needs some annotation (`disallow_incomplete_defs`).

## Left to do, in this order

Respect the RAM rules: one heavy thing at a time, `--memory=1g`, batch size 32 or less.

1. `docker system df`. The evaluate image `ecgops-evaluate:latest` (341 MB) is built and
   current; prune the dangling images and build cache with `docker image prune -f` and
   `docker builder prune -f`. Rebuild only if src/ changes.
2. Run evaluate in the container (the command is in the README "Docker" section, with
   `inference.batch_size=32 tracking.mlflow.enabled=false`). It must show AUC 0.8800,
   W4 253 / W8 569, 0 differences and ALL CHECKS PASS. Then prune again.
3. Build the train image, then run
   `training.epochs=1 training.limit=64 tracking.mlflow.enabled=false` with `--memory=1g`
   and the models/ mount. Record the size. Prune. If the train image fails because sympy
   is missing (torch.optim -> dynamo), remove `sympy`/`mpmath` from SKIP_PACKAGES in
   train.dockerfile only.
4. `uv sync` (installs the new `registry-check` / `research-summary` scripts), then
   `docker compose up -d postgres minio minio-init mlflow` (no prometheus/grafana).
5. `uv run evaluate inference.batch_size=32`. This logs the `evaluate` run and registers
   `ecg-omi-ensemble`. Check it in the UI at http://localhost:5000.
6. `uv run research-summary`, which logs the run `research-summary`.
7. `uv run registry-check`. It must print AUC 0.8800 PASS. It sets
   `MLFLOW_ENABLE_PROXY_MULTIPART_DOWNLOAD=false`.
8. `docker compose stop mlflow minio postgres`.
9. Run `uv run evaluate tracking.mlflow.enabled=false` once more (or let the Docker run
   write it) so that `reports/omi_verification.json` is rewritten with LF and a final
   newline. Check that `uv run pre-commit run end-of-file-fixer --all-files` no longer
   changes it.
10. With Docker idle: `uv run ruff check .`, `uv run ruff format --check .`,
    `uv run mypy src`, `uv run pytest`, `uv run pre-commit run --all-files`,
    `uv lock --check`.
11. Update the branch protection required checks: `docker build (train)` and
    `docker build (evaluate)`.
12. Out of scope but noticed: the README is still largely PTBDB-era (Quick start,
    "Run the local website", Layout, Training sections). Rewrite it for OMI.

Note: the killed container `ecgops-eval-check` was in the "Dead" state with removal in progress at 01:03. If `docker ps -a` still lists it, run `docker rm -f ecgops-eval-check` (or restart Docker Desktop).
