"""Monitoring of the API (M8): Prometheus metrics and the prediction log.

Every prediction is appended to ``logs/predictions.jsonl`` as one JSON line: time, file name,
P(OMI), the decision for each cost weight, latency and simple per-lead input statistics
(mean / std / min / max in mV). The raw signal is never logged. ``scripts/drift_report.py``
compares those statistics with the same ones computed on TEST_INT (:func:`lead_stats`).
"""

from __future__ import annotations

import json
import logging
import threading
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from prometheus_client import CollectorRegistry, Counter, Histogram

from ecgops.data import LEADS

log = logging.getLogger(__name__)

STATS = ("mean", "std", "min", "max")
LATENCY_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0)


def lead_stats(x: np.ndarray) -> dict[str, dict[str, float]]:
    """Per-lead mean / std / min / max of one (n_leads, n_samples) median beat in mV."""
    if x.ndim != 2 or x.shape[0] != len(LEADS):
        raise ValueError(f"expected ({len(LEADS)}, n_samples), got {x.shape}")
    x64 = x.astype(np.float64)
    values = {
        "mean": x64.mean(axis=1),
        "std": x64.std(axis=1),
        "min": x64.min(axis=1),
        "max": x64.max(axis=1),
    }
    return {lead: {s: round(float(values[s][i]), 5) for s in STATS} for i, lead in enumerate(LEADS)}


class PredictionLog:
    """Append-only JSONL log of predictions (thread-safe; the folder is created on demand)."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._lock = threading.Lock()

    def write(
        self,
        *,
        file_name: str,
        p_omi: float,
        decisions: Mapping[str, bool],
        latency_ms: float,
        stats: Mapping[str, Mapping[str, float]],
        endpoint: str,
    ) -> dict[str, Any]:
        record = {
            "timestamp": datetime.now(UTC).isoformat(timespec="milliseconds"),
            "endpoint": endpoint,
            "file": file_name,
            "p_omi": round(float(p_omi), 6),
            "decisions": {k: bool(v) for k, v in decisions.items()},
            "latency_ms": round(float(latency_ms), 3),
            "lead_stats": stats,
        }
        line = json.dumps(record, separators=(",", ":")) + "\n"
        try:
            with self._lock:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with self.path.open("a", encoding="utf-8", newline="\n") as f:
                    f.write(line)
        except OSError as exc:  # monitoring must never break a prediction
            log.warning("Could not write the prediction log %s: %s", self.path, exc)
        return record


def read_prediction_log(path: str | Path) -> list[dict[str, Any]]:
    """All records of a predictions.jsonl file (malformed lines are skipped with a warning)."""
    records = []
    with Path(path).open(encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                log.warning("%s:%d: not valid JSON, skipped", path, n)
    return records


class ApiMetrics:
    """Prometheus metrics of the API, in their own registry (one per app instance)."""

    def __init__(self) -> None:
        self.registry = CollectorRegistry()
        self.requests = Counter(
            "ecgops_api_requests",
            "HTTP requests by endpoint, method and status code",
            ["endpoint", "method", "status"],
            registry=self.registry,
        )
        self.latency = Histogram(
            "ecgops_api_request_latency_seconds",
            "Request latency by endpoint (whole request, including file parsing)",
            ["endpoint"],
            buckets=LATENCY_BUCKETS,
            registry=self.registry,
        )
        self.inference_latency = Histogram(
            "ecgops_api_inference_latency_seconds",
            "Model inference time per request (ensemble forward pass only)",
            buckets=LATENCY_BUCKETS,
            registry=self.registry,
        )
        self.predictions = Counter(
            "ecgops_api_predictions",
            "ECGs scored by the model",
            registry=self.registry,
        )
        self.omi_decisions = Counter(
            "ecgops_api_omi_decisions",
            "ECGs decided as OMI, by cost weight (W4 = standard, W8 = high sensitivity)",
            ["weight"],
            registry=self.registry,
        )
        self.errors = Counter(
            "ecgops_api_errors",
            "Failed requests (4xx and 5xx) by endpoint and status code",
            ["endpoint", "status"],
            registry=self.registry,
        )
