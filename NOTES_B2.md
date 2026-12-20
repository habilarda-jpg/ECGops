# NOTES_B2: Docker (M3), MLflow (M4), finish

Branch `feature/chongqing-omi`. Session 1 (2026-12-20, until 01:05) wrote the code and was
committed as e5cb13d / fd81af6 / 2f51de9. Session 2 (2026-12-20, 12:00-16:00) ran every
check below and made 2 small fixes (not committed yet). Nothing pushed, `dvc push` not run.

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


### Session 2 changes (uncommitted)

- `dockerfiles/train.dockerfile`: sympy/mpmath are no longer skipped. The first smoke run
  failed with `ModuleNotFoundError: sympy` (`torch.optim.Adam` -> `torch._dynamo` ->
  `symbolic_shapes`). The builder check now also creates an `Adam` optimizer, so a missing
  dependency fails at build time. evaluate.dockerfile still skips them (no optimizer).
- `src/ecgops/registry.py`:
  - `stage_package` copies with `read_bytes`/`write_bytes` instead of `shutil.copyfile`.
    In the container, `log_model` failed with `[Errno 12] Cannot allocate memory` when it
    copied `fullA-s2.pt` from the Docker Desktop bind mount (sendfile under VM memory
    pressure). Checked locally: the staged files are byte-identical.
  - `from mlflow.pyfunc import PythonModel`, with the `# type: ignore[misc]` dropped, fixes
    mypy (`mlflow.pyfunc.PythonModel` not defined, plus an unused ignore).
  - The `ecgops-evaluate:latest` image predates both fixes. Rebuild it before the next
    containerised MLflow run.
- `reports/omi_verification.json`: rewritten by the Docker evaluate run (LF, final newline).
  Only `test_csv_max_abs_dp` changed (5.639e-07 -> 5.565e-07, batch size 32 vs 64).

## Check results (session 2)

| Check | Result |
|---|---|
| Prune (dangling images + build cache) | 12.67 GB reclaimed at the start, then 9.15 GB more after the train builds |
| evaluate in the container (`--memory=1g`, batch 32, MLflow off) | PASS: TEST_INT AUC 0.8800 (n=461), W4 253 / 0 diff, W8 569 / 0 diff, max abs dp 5.4e-07 / 5.6e-07, ALL CHECKS PASS. 12m45s, peak about 460 MiB |
| train image build | PASS after the sympy fix (the first build was fine; the smoke run failed on sympy) |
| train smoke run (`--memory=1g`, epochs=1, limit=64, MLflow off) | PASS: 1 epoch, val AUC 0.7227, wrote `models/omi/omi-full-s42.pt` + `.json` (gitignored, smoke output, can be deleted) |
| Image sizes (content / on disk) | evaluate 341 MB / 1.55 GB; train 346 MB / 1.58 GB (`docker image ls --tree`) |
| MLflow stack | `docker compose up -d postgres minio minio-init mlflow`, healthy after about 15 min (slow start under memory pressure) |
| evaluate with MLflow | Run `evaluate` `1211989da2814a0c96151e54b6ec49f4`, experiment `ecgops-omi` (id 3): 35 metrics, 55 params, artifacts config.yaml / platform / verification, test_int_auc 0.87999774, all_checks_ok 1. It ran in the evaluate container on `ecgops_default` (tracking_uri http://mlflow:5000): host-side `uv run evaluate` was starved (14 CPU-s in 12 min, 84 MB free RAM) and was stopped |
| model logging / registry | In the container, `log_model` hit ENOMEM (see above). It was re-attached to the same run with a one-off script (staged copy + `log_ensemble_model` inside `start_run(run_id=...)`). Result: logged model `m-1dfd7b6fdd9943599845f8de5ebc315b`, registered **`ecg-omi-ensemble` version 1**, READY |
| research-summary | Run `research-summary` `cc89cd1ae2154e7cad81b391d97262a0`: 307 metrics, 50 params, artifacts reference/ + config.yaml |
| registry-check | `models:/ecg-omi-ensemble/latest` (run 1211989d...): TEST_INT n=461 AUC 0.8800 (expected 0.8800), PASS. The default batch size 64 was used |
| Stack stopped | `docker compose stop mlflow minio postgres` |
| ruff check . / ruff format --check . | PASS / PASS (23 files) |
| uv lock --check | PASS |
| mypy src | PASS after the registry import fix (10 files) |
| pytest | 38 passed, 1 warning (the known MLflow `predict` type-hint warning), 8m03s |
| pre-commit run --all-files | PASS. end-of-file-fixer no longer touches `reports/omi_verification.json` |

Known nit, still open: the MLflow UserWarning about the `predict` type hint (`model_input: Any`).

## Left to do

1. Commit the session 2 changes (train.dockerfile, registry.py, reports/omi_verification.json,
   NOTES_B2.md).
2. Rebuild `ecgops-evaluate:latest` (it lacks the registry.py fix), ideally with Docker
   otherwise idle. CI builds both images on push.
3. Update the branch protection required checks to `docker build (train)` and
   `docker build (evaluate)` (GitHub settings, not done from here).
4. Optional: delete the smoke output `models/omi/omi-full-s42.{pt,json}`.
5. Out of scope but noticed: the README is still largely PTBDB-era (Quick start, "Run the
   local website", Layout, Training sections). Rewrite it for OMI.
6. Machine note: with the MLflow stack up, host-side torch runs starve (Docker VM 1.6 GB +
   Windows on 3.4 GB). Run heavy MLflow steps in the container on `ecgops_default`.
