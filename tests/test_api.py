"""FastAPI service (src/ecgops/api.py): endpoints, validation, prediction log and metrics.

The real ensemble is used when the OMI package is present (after ``dvc pull``); otherwise (CI)
a tiny fake ensemble stands in, so these tests never need the DVC data.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from omegaconf import DictConfig

from ecgops.api import NO_OMI_MESSAGE, OMI_MESSAGE, Predictor, create_app
from ecgops.data import LEADS
from ecgops.ensemble import threshold_for
from ecgops.monitoring import read_prediction_log
from ecgops.utils import PROJECT_ROOT
from tests.conftest import PACKAGE_DIR, FakeEnsemble

PACKAGE_AVAILABLE = (PACKAGE_DIR / "models" / "model_card.json").is_file()
SAMPLES_DIR = PROJECT_ROOT / "samples"


@pytest.fixture(scope="module")
def predictor() -> Predictor:
    """The real OMIEnsemble when the package is there, else the fake one."""
    if not PACKAGE_AVAILABLE:
        return FakeEnsemble()
    from ecgops.api import load_config, load_ensemble, make_state

    state = make_state(load_config(["inference.device=cpu", "inference.batch_size=8"]))
    return load_ensemble(state)


@pytest.fixture
def api_cfg(tmp_path: Path, compose_cfg: Callable[..., DictConfig]) -> DictConfig:
    return compose_cfg(
        [
            f"api.prediction_log={(tmp_path / 'logs' / 'predictions.jsonl').as_posix()}",
            "api.max_batch_files=3",
            "inference.device=cpu",
        ]
    )


@pytest.fixture
def client(api_cfg: DictConfig, predictor: Predictor) -> Iterator[TestClient]:
    with TestClient(create_app(api_cfg, predictor=predictor)) as c:
        yield c


def upload(data: bytes, name: str = "ecg.med") -> dict[str, tuple[str, bytes, str]]:
    return {"file": (name, data, "application/octet-stream")}


# ----------------------------------------------------------------------------- basics


def test_health(client: TestClient) -> None:
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["members"]
    assert body["default_weight"] == "W4"
    thresholds = {w["weight"]: w["threshold"] for w in body["weights"]}
    assert thresholds == pytest.approx({"W4": 0.2, "W8": 1 / 9})
    assert body["input"]["bytes"] == 12000
    assert body["input"]["leads"] == list(LEADS)


def test_web_page_and_static_files(client: TestClient) -> None:
    page = client.get("/")
    assert page.status_code == 200
    assert "OMI decision support" in page.text
    assert "not a medical device" not in page.text.lower()
    for name in ("app.js", "style.css"):
        assert client.get(f"/static/{name}").status_code == 200


def test_samples(client: TestClient) -> None:
    samples = client.get("/samples").json()
    assert {s["label"] for s in samples} == {"OMI", "No OMI"}
    assert len(samples) == 3
    one = client.get(f"/samples/{samples[0]['file']}")
    assert one.status_code == 200 and len(one.content) == 12000
    assert client.get("/samples/..%2Fpyproject.toml").status_code == 404
    assert client.get("/samples/unknown.med").status_code == 404


# ----------------------------------------------------------------------------- /predict


def check_prediction(pred: dict, weight: str = "W4") -> None:
    p = pred["p_omi"]
    assert 0.0 <= p <= 1.0
    assert pred["decision"]["weight"] == weight
    for d in pred["decisions"]:
        assert d["threshold"] == pytest.approx(threshold_for(d["w"]))
        assert d["omi"] == (p >= d["threshold"])
    assert pred["message"] == (OMI_MESSAGE if pred["decision"]["omi"] else NO_OMI_MESSAGE)
    assert pred["latency_ms"] > 0


def test_predict_synthetic(client: TestClient, med_bytes: bytes, api_cfg: DictConfig) -> None:
    response = client.post("/predict", files=upload(med_bytes, "synthetic.med"))
    assert response.status_code == 200, response.text
    body = response.json()
    check_prediction(body)
    assert body["file"] == "synthetic.med"
    assert "supports" in body["note"]

    records = read_prediction_log(api_cfg.api.prediction_log)
    assert len(records) == 1
    rec = records[0]
    assert rec["file"] == "synthetic.med" and rec["endpoint"] == "/predict"
    assert rec["p_omi"] == pytest.approx(body["p_omi"], abs=1e-6)
    assert set(rec["decisions"]) == {"W4", "W8"}
    assert list(rec["lead_stats"]) == list(LEADS)
    assert set(rec["lead_stats"]["V1"]) == {"mean", "std", "min", "max"}
    assert "signal" not in rec and len(Path(api_cfg.api.prediction_log).read_text()) < 3000


def test_predict_weight(client: TestClient, med_bytes: bytes) -> None:
    body = client.post("/predict?weight=W8", files=upload(med_bytes)).json()
    check_prediction(body, "W8")
    assert client.post("/predict?weight=8", files=upload(med_bytes)).status_code == 200
    bad = client.post("/predict?weight=W5", files=upload(med_bytes))
    assert bad.status_code == 422 and "W4, W8" in bad.json()["detail"]


@pytest.mark.parametrize(
    ("data", "name", "status", "text"),
    [
        (b"\x00\x01" * 100, "short.med", 422, "wrong size, 200 bytes"),
        (b"\x00\x01" * 7000, "long.med", 422, "more than 12000"),
        (b"\x00" * 12000, "ecg.csv", 415, "unsupported file type"),
        (b"", "empty.med", 400, "empty"),
    ],
    ids=["too-short", "too-long", "not-med", "empty"],
)
def test_predict_rejects_bad_files(
    client: TestClient, data: bytes, name: str, status: int, text: str
) -> None:
    response = client.post("/predict", files=upload(data, name))
    assert response.status_code == status
    assert text in response.json()["detail"]


def test_predict_needs_a_file(client: TestClient) -> None:
    assert client.post("/predict").status_code == 422


# ----------------------------------------------------------------------------- batch


def test_predict_batch(client: TestClient, med_bytes: bytes, api_cfg: DictConfig) -> None:
    rng = np.random.default_rng(1)
    other = rng.integers(-500, 500, size=(500, 12)).astype("<i2").tobytes()
    files = [
        ("files", ("a.med", med_bytes, "application/octet-stream")),
        ("files", ("b.med", other, "application/octet-stream")),
    ]
    response = client.post("/predict/batch", files=files)
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["count"] == 2
    assert [p["file"] for p in body["predictions"]] == ["a.med", "b.med"]
    for pred in body["predictions"]:
        check_prediction(pred)
    single = client.post("/predict", files=upload(med_bytes, "a.med")).json()
    assert body["predictions"][0]["p_omi"] == pytest.approx(single["p_omi"], abs=1e-6)
    assert len(read_prediction_log(api_cfg.api.prediction_log)) == 3


def test_predict_batch_errors(client: TestClient, med_bytes: bytes) -> None:
    def part(name: str, data: bytes) -> tuple[str, tuple[str, bytes, str]]:
        return ("files", (name, data, "application/octet-stream"))

    bad = client.post("/predict/batch", files=[part("ok.med", med_bytes), part("x.med", b"12")])
    assert bad.status_code == 422 and "x.med" in bad.json()["detail"]
    too_many = client.post("/predict/batch", files=[part(f"{i}.med", med_bytes) for i in range(4)])
    assert too_many.status_code == 413


# ----------------------------------------------------------------------------- metrics


def test_metrics(client: TestClient, med_bytes: bytes) -> None:
    client.post("/predict", files=upload(med_bytes))
    client.post("/predict", files=upload(b"12", "bad.med"))
    text = client.get("/metrics").text
    assert 'ecgops_api_requests_total{endpoint="/predict",method="POST",status="200"} 1.0' in text
    assert 'ecgops_api_errors_total{endpoint="/predict",status="422"} 1.0' in text
    assert "ecgops_api_predictions_total 1.0" in text
    assert 'ecgops_api_request_latency_seconds_bucket{endpoint="/predict",le="+Inf"} 2.0' in text
    assert "ecgops_api_inference_latency_seconds_count 1.0" in text
    assert "# TYPE ecgops_api_omi_decisions_total counter" in text


def test_metrics_count_omi_decisions(api_cfg: DictConfig, med_bytes: bytes) -> None:
    class Always:
        member_names = ["always"]

        def predict_proba(self, x: np.ndarray) -> np.ndarray:
            return np.full(len(x), 0.15)  # between the W8 (0.111) and W4 (0.2) thresholds

    with TestClient(create_app(api_cfg, predictor=Always())) as c:
        body = c.post("/predict", files=upload(med_bytes)).json()
        text = c.get("/metrics").text
    assert body["decision"]["omi"] is False
    assert {d["weight"]: d["omi"] for d in body["decisions"]} == {"W4": False, "W8": True}
    assert 'ecgops_api_omi_decisions_total{weight="W8"} 1.0' in text
    assert 'weight="W4"' not in text


# ----------------------------------------------------------------------------- real package


@pytest.mark.requires_data
def test_samples_match_reference_probabilities(client: TestClient) -> None:
    """The API reproduces the package's TEST_INT probabilities for the 3 example ECGs."""
    ref = pd.read_csv(PACKAGE_DIR / "reference" / "test_int_ensemble_probs.csv")
    ref_p = dict(zip(ref["ecg_med_record"], ref["p_omi_ensemble"], strict=True))
    for sample in client.get("/samples").json():
        data = (SAMPLES_DIR / sample["file"]).read_bytes()
        body = client.post("/predict", files=upload(data, sample["file"])).json()
        assert body["p_omi"] == pytest.approx(ref_p[sample["record"]], abs=1e-4)
