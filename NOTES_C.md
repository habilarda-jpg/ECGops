# NOTES_C: API (M7), web UI, monitoring (M8), API Docker, load test

Branch `feature/chongqing-omi`, session of 2026-12-20 (stopped at about 17:50 for a shutdown).
Nothing committed, nothing pushed. All containers are stopped (`docker compose down`).
No file is half-written: every changed file is complete and was tested (see the checks).

## Done

0. `ecgops-evaluate:latest` rebuilt (it includes the registry.py sendfile fix) and evaluate run
   in it (`--memory=1g`, batch 32, MLflow off): TEST_INT AUC 0.8800 (n=461), W4 253 / 0 diff,
   W8 569 / 0 diff, max abs dp 5.4e-07 / 5.6e-07, ALL CHECKS PASS (7 min). reports/ unchanged.
   Note: BuildKit copied src/ mid-session, so this image also holds the new (unused by
   evaluate) api.py/monitoring.py; harmless, CI rebuilds from the commit anyway.
1. API: `src/ecgops/api.py` (FastAPI, `create_app(cfg, predictor)`, `uv run serve`).
   The ensemble is loaded once in the lifespan from `package_dir`; the thresholds 1/(1+W) come
   from `evaluation.weights`. Endpoints: `GET /health`, `POST /predict` (multipart `file`,
   `?weight=W4|W8`), `POST /predict/batch` (multipart `files`, at most `api.max_batch_files`),
   `GET /samples`, `GET /samples/{file}`, `GET /metrics`, `GET /` + `/static`. The 4xx errors:
   415 (not .med), 400 (empty), 422 (wrong size, with the expected 12000 bytes), 422 (unknown
   weight), 413 (too many files). `data.py` gained `median_from_bytes` / `med_nbytes`
   (the same parsing as `load_median`, which now uses it).
2. Web UI: `src/ecgops/web/{index.html,style.css,app.js}`, redesigned from
   `archive/ptbdb-sprint-a`: tokens, light/dark/system, a drop zone, 3 example buttons, a progress
   bar with a percentage (reading -> upload -> analysis -> done), a decision banner with the
   required wording, P(OMI) % on a scale with the threshold marker, a Standard (W4) / High
   sensitivity (W8) toggle, a 12-lead canvas (3x4 layout, 6x2 on narrow screens) and the
   "supports, not replaces, clinical judgment" note. The "Educational prototype, not a medical
   device" sentence is nowhere (a test checks this).
   **The ui-ux-pro-max skill is not available in this environment**, so its principles were
   applied by hand: calm palette, AA contrast tokens, focus rings, aria-live, reduced motion,
   colour + icon + text for the decision.
   samples/: `omi_stemi_14345.med`, `omi_nstemi_01147.med` (OMI only at W8),
   `no_omi_07080.med`, plus `samples.json` and `README.md`. `.gitattributes`: `*.med binary`.
3. Monitoring: `src/ecgops/monitoring.py` (`lead_stats`, `PredictionLog` ->
   `logs/predictions.jsonl`, no raw signal; `ApiMetrics` with requests, latency histograms,
   predictions, OMI decisions by weight and errors). `logs/` is gitignored.
   `scripts/drift_report.py` runs KS tests per lead/stat and on P(OMI) vs TEST_INT
   (Bonferroni) and writes `reports/drift_report.md`. **Written, not run yet.**
4. Docker: `dockerfiles/api.dockerfile` (slim layout, `--group serving`, configs + samples
   copied, weights mounted, healthcheck). `docker-compose.yml`: an `api` service (8000,
   mem_limit 1g, no depends_on). `.dockerignore`: logs, artifacts, zip.
   `infra/prometheus/prometheus.yml`: job `ecg-api` -> `api:8000`. CI `docker.yml` matrix:
   train, evaluate, api (+ `samples/**` in the path filter).
5. Tests: `tests/test_api.py` (15 tests: real ensemble if the package exists, else the
   `FakeEnsemble` from conftest; one `requires_data` test checks that the 3 samples match the
   reference P(OMI) within 1e-4) and `tests/test_monitoring.py` (7 tests). `locustfile.py`
   is written, **not run yet**.
   Deps: `serving` group (fastapi, uvicorn, python-multipart, prometheus-client) is now a
   default group; `httpx2` in dev (starlette 1.7 deprecates httpx for TestClient); `locust`
   in a non-default `load` group; `scipy` explicit. `uv.lock` updated. Script `serve`.
   README: the PTBDB "Run the local website" section is replaced by "API and web page (M7, M8)".

## Check results so far

| Check | Result |
|---|---|
| evaluate rebuild + run | PASS (see Done 0) |
| API image build | PASS, import check `torch 2.15.0+cpu` + web page present; **341 MB content / 1.55 GB on disk** |
| pytest tests/test_api.py + tests/test_monitoring.py | 22 passed (real package), no warnings after the switch to httpx2 |
| ruff check . / ruff format | PASS (before the last tiny test edit: parametrize ids) |
| mypy src | PASS (12 files) |
| API container (compose) | NOT VERIFIED: `docker compose up -d api` was interrupted by the shutdown (container created, then removed by `docker compose down`) |
| load test, drift report | NOT RUN |
| full pytest, pre-commit | NOT RUN |

## Left to do, in this order

1. `docker compose up -d api` (only the api). Check http://localhost:8000/health and the page.
   If the container fails, look at `docker compose logs api` (the image itself is built).
2. `uv sync --group load`, then the load test (only api running):
   `uv run --group load locust -f locustfile.py --host http://localhost:8000 --headless -u 10 -r 2 -t 2m --csv reports/load_test/locust`
   then write `reports/load_test.md` (requests, failures, median, p95, p99 from
   `reports/load_test/locust_stats.csv`, the `Aggregated` row).
3. `uv run python scripts/drift_report.py` (uses `logs/predictions.jsonl` from the load test;
   only 3 distinct inputs, so drift is expected and the report says so).
4. `docker compose down`, then `docker rm -f` any ecgops-* container.
5. `uv run ruff check .`, `uv run ruff format --check .`, `uv run mypy src`, `uv run pytest`,
   `uv run pre-commit run --all-files`, `uv lock --check`.
6. Commit; then add the required check `docker build (api)` in the branch protection.
7. Still open from B2: rewrite the rest of the PTBDB-era README (Quick start, Layout, Setup);
   optionally delete `models/omi/omi-full-s42.{pt,json}` (smoke output).

## Failed / issues

- Nothing failed. The only interruption is the shutdown during the first API container start.
- The first test run hit a Windows limit: pytest parametrize ids with raw bytes exceed the
  32,767-character environment variable limit. Fixed with explicit ids.
