"""Monitoring helpers (src/ecgops/monitoring.py) and the bytes loader used by the API."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from ecgops.data import LEADS, load_median, med_nbytes, median_from_bytes
from ecgops.monitoring import PredictionLog, lead_stats, read_prediction_log
from tests.conftest import random_med


def test_median_from_bytes_matches_load_median(tmp_path: Path) -> None:
    path = tmp_path / "a.med"
    random_med(path, seed=3)
    assert med_nbytes() == 12000
    np.testing.assert_array_equal(median_from_bytes(path.read_bytes()), load_median(path))


@pytest.mark.parametrize("n_bytes", [0, 11998, 12002, 11999])
def test_median_from_bytes_rejects_wrong_sizes(n_bytes: int) -> None:
    with pytest.raises(ValueError, match="x.med"):
        median_from_bytes(b"\x00" * n_bytes, source="x.med")


def test_lead_stats() -> None:
    x = np.zeros((12, 500), dtype=np.float32)
    x[1] = np.linspace(-1, 1, 500)
    stats = lead_stats(x)
    assert list(stats) == list(LEADS)
    assert stats["I"] == {"mean": 0.0, "std": 0.0, "min": 0.0, "max": 0.0}
    assert stats["II"]["min"] == -1.0 and stats["II"]["max"] == 1.0
    assert stats["II"]["std"] == pytest.approx(np.linspace(-1, 1, 500).std(), abs=1e-5)
    with pytest.raises(ValueError):
        lead_stats(x[:6])


def test_prediction_log_roundtrip(tmp_path: Path) -> None:
    path = tmp_path / "logs" / "predictions.jsonl"
    log = PredictionLog(path)
    stats = lead_stats(np.ones((12, 500), dtype=np.float32))
    for i in range(2):
        log.write(
            file_name=f"{i}.med",
            p_omi=0.25,
            decisions={"W4": True, "W8": True},
            latency_ms=12.3456,
            stats=stats,
            endpoint="/predict",
        )
    path.write_text(path.read_text() + "not json\n", encoding="utf-8")
    records = read_prediction_log(path)
    assert [r["file"] for r in records] == ["0.med", "1.med"]
    assert records[0]["latency_ms"] == 12.346
    assert records[0]["lead_stats"]["V6"]["mean"] == 1.0
    assert records[0]["timestamp"].endswith("+00:00")
