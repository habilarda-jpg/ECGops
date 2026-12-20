# ECGops

ECGops detects occlusion myocardial infarction (OMI) from a 12-lead ECG. A small ensemble of
1D CNNs reads the median beat of the ECG and returns the probability of OMI, and a FastAPI
service with a web page puts that in front of a doctor as decision support. The repository
holds the whole local pipeline: versioned data, configured training, experiment tracking, a
model registry, Docker images, CI, the API, monitoring and a load test.

The earlier PTBDB version of this project is kept in branch `archive/ptbdb-sprint-a` / tag `v0.1-ptbdb`.

## The problem

An occluded coronary artery needs urgent reperfusion. The usual ECG rule for sending a
patient to the cath lab is STEMI (ST elevation), but many occlusions do not produce ST
elevation. These NSTEMI-type OMIs are missed by the standard criteria and treated late. The
goal here is a model that finds OMI on the ECG, including the NSTEMI-type cases.

## Data

The Chongqing ACS ECG dataset (Du et al., *Scientific Data* 13:1009, 2026; figshare
[10.6084/m9.figshare.29925314](https://doi.org/10.6084/m9.figshare.29925314), CC0). Each ECG
comes with a 12-lead median beat of 500 samples per lead (12 x 500), stored as a `.med` file.

- The course's balanced set has 2,307 ECGs: DEV-train 1,476, DEV-val 370 and TEST_INT 461.
  TEST_INT is the internal test set used for every comparison below.
- The external test set `test.csv` has 1,995 ECGs, 128 of them OMI. Its labels are hidden;
  predictions are scored on the course platform.

The data and the trained model package are tracked with DVC (`data/raw.dvc`,
`artifacts/omi_package.dvc`), not with git.

## Research: cost-sensitive deep active learning

The research question was whether cost-sensitive deep active learning (CSDAL) can reach a
good OMI model with fewer labelled ECGs. TEST_INT AUC, mean of 3 seeds:

| Query strategy | TEST_INT AUC |
|---|---|
| Random | 0.804 |
| Uncertainty | 0.804 |
| Coreset | 0.819 |
| Hybrid | 0.821 |
| k-center | 0.816 |
| Hybrid + k-center | 0.835 ± 0.021 |

For comparison, the paper's CNN trained on all labelled data reaches 0.865 ± 0.009 in 5-fold
cross-validation. Other architectures on the same data: AlexNet-1D 0.860, VGG-1D 0.841,
ResNet-1D 0.826, EfficientNet-1D 0.769. The raw 10 s signal instead of the median beat gave
0.723.

**Finding:** on this data, active learning did not beat training on all labelled data. More
data helped most, and that is what the final model does.

## Final model

- The paper's CNN (888,314 parameters), trained on the whole `train.csv` except the patients
  in DEV-val and TEST_INT: 17,085 ECGs, 739 of them OMI.
- Three seeds (42, 1, 2); the ensemble's P(OMI) is the mean of the three softmax outputs.
- TEST_INT AUC: **0.8800**.
- Decision: OMI if P(OMI) >= 1/(1+W). W4 (threshold 0.2) is the default; W8 (threshold
  0.111) is the high-sensitivity setting.

Results on the external `test.csv` (course platform, hidden labels):

| | Sensitivity | Specificity | PPV | NPV | Accuracy | F1 |
|---|---|---|---|---|---|---|
| **This ensemble, W4** | 0.6875 | 0.9116 | 0.3478 | 0.9770 | 0.8972 | 0.4619 |
| **This ensemble, W8** | 0.8984 | 0.7568 | 0.2021 | 0.9909 | 0.7659 | 0.3300 |
| Paper CNN (reference) | 0.697 | 0.873 | 0.277 | | | 0.396 |
| Cardiologist 1 | 0.277 | 0.972 | | | | |
| Cardiologist 2 | 0.429 | 0.941 | | | | |

Only 6.4 % of `test.csv` is OMI, so a model that always says "no OMI" would get 0.936
accuracy. AUC, sensitivity and F1 are the metrics that matter here. At W8 the ensemble finds
about 9 of 10 occlusions, more than twice the sensitivity of either cardiologist, at the cost
of more false alarms.

`uv run evaluate` reproduces these results from the package: TEST_INT AUC 0.8800 and the same
W4 / W8 decisions on `test.csv` as the submitted files (`reports/omi_verification.json`).

## Engineering

```mermaid
flowchart LR
    raw["Chongqing ACS data<br/>train.csv, test.csv, .med median beats"] --> dvc["DVC<br/>MinIO remote"]
    dvc --> train["Training<br/>uv run train, Hydra configs"]
    train --> mlflow["MLflow<br/>tracking and model registry"]
    mlflow --> evaluate["Evaluation<br/>uv run evaluate"]
    evaluate --> api["FastAPI and web UI<br/>uv run serve"]
    api --> log["Prediction log<br/>logs/predictions.jsonl"]
    api --> prom["Prometheus<br/>GET /metrics"]
    log --> drift["Drift report<br/>scripts/drift_report.py"]

    subgraph ci["GitHub Actions"]
        lint["lint<br/>ruff, mypy, uv lock --check"]
        tests["tests<br/>pytest on Python 3.12 and 3.13"]
        build["docker build<br/>train, evaluate, api"]
    end
    ci -.-> train
```

What was used, and what it does here:

- **uv** manages Python 3.12 and every dependency (`pyproject.toml`, `uv.lock`). Optional
  groups: `load` (Locust) and `wandb`.
- **DVC** versions the data and the model package, with a MinIO bucket as the remote.
- **Hydra** holds every setting in `configs/` (data, model, training, evaluation, API); any
  value can be changed from the command line, e.g. `uv run train seed=1`.
- **MLflow** (PostgreSQL + MinIO, started with Docker Compose) tracks training and evaluation
  runs. `uv run evaluate` registers the ensemble as `ecg-omi-ensemble` when every check
  passes, and `uv run registry-check` loads it back from the registry and scores TEST_INT.
- **Docker**: three CPU-only images, `train`, `evaluate` and `api`. Data and weights are
  mounted read-only instead of being copied in.
- **GitHub Actions**: lint (ruff, mypy, lock check), tests on Python 3.12 and 3.13, and a
  build of each Docker image. **pre-commit** runs ruff and basic file checks before each
  commit.
- **pytest**: 60 tests, covering data loading, the model, training, the ensemble,
  verification, tracking, the API and monitoring. Tests that need the real data are skipped
  when it is not pulled.
- **FastAPI + web UI**: `POST /predict` takes one `.med` file and returns P(OMI) and the
  decision at W4 and W8. The web page has a drop zone, three example ECGs, a progress bar,
  the decision, P(OMI) on a scale with the threshold, a W4 / W8 switch, the 12-lead plot and
  a light / dark theme. It says plainly that the result supports, and does not replace,
  clinical judgment.
- **Monitoring**: `GET /metrics` exposes request counts, latency, predictions and OMI
  decisions for Prometheus. Every prediction is written to `logs/predictions.jsonl` (lead
  statistics and the result, never the signal). `scripts/drift_report.py` compares those
  inputs and P(OMI) with TEST_INT (Kolmogorov-Smirnov tests) and writes
  `reports/drift_report.md`.
- **Locust load test**: 10 users for 2 minutes against the API container, on a laptop with
  3.4 GB RAM and a 1 GB memory limit on the container: 640 requests, 0 failures, 5.47
  requests/s, median 250 ms, p95 1.8 s, p99 4.1 s. The container used 471 MiB. The slow
  tail comes from one worker queueing requests (`reports/load_test.md`).

## Run it locally

Requires [uv](https://docs.astral.sh/uv/) and Docker.

```powershell
git clone https://github.com/habilarda-jpg/ECGops.git
cd ECGops
uv sync                                         # Python 3.12, dependencies, dev tools
Copy-Item .env.example .env                     # then set the passwords in .env
docker compose up -d minio minio-init           # the DVC remote
uv run dvc pull                                 # data/raw/chongqing and artifacts/omi_package
```

`dvc pull` needs a MinIO remote that already holds the data. On a new machine, put the
dataset from figshare in `data/raw/chongqing/` instead; the model package
(`artifacts/omi_package/`) comes only from the DVC remote.

Check the model against the package (writes `reports/omi_verification.json`, MLflow off):

```powershell
uv run evaluate tracking.mlflow.enabled=false
```

Start the API and the web page, then open <http://localhost:8000>:

```powershell
uv run serve                                    # or, in Docker: docker compose up -d api
```

Pick one of the three example ECGs or drop a `.med` file. From the command line:
`curl -F "file=@samples/omi_stemi_14345.med" http://localhost:8000/predict`.
In Docker the API needs 2 to 3 minutes to load the model before it answers.

MLflow, to track runs and use the registry:

```powershell
docker compose up -d postgres minio minio-init mlflow   # http://localhost:5000
uv run evaluate                                         # logs the run, registers ecg-omi-ensemble
uv run registry-check                                   # loads the registered model, scores TEST_INT
```

Training one ensemble member (seeds 42, 1 and 2 were used):

```powershell
uv run train seed=1                             # writes models/omi/omi-full-s1.pt
```

Checks, as in CI:

```powershell
uv run ruff check .; uv run ruff format --check .; uv run mypy src; uv run pytest
uv run pre-commit install                       # run the hooks on every commit
```

Load test and drift report (start only the API first):

```powershell
uv sync --group load
uv run --group load locust -f locustfile.py --host http://localhost:8000 --headless -u 10 -r 2 -t 2m --csv reports/load_test/locust
uv run python scripts/drift_report.py
```

`reports/README.md` lists every report in `reports/`.

## Limits

- One hospital's cohort. How the model does on other populations, devices or filters is not
  known; the drift report is there to notice inputs that stop looking like TEST_INT.
- The input is a precomputed median beat. The model does not see rhythm or beat-to-beat
  changes, and it does not take a raw ECG recording.
- The API runs one worker on CPU. It is correct under load, but the p99 latency is about 4 s
  with 10 users.
