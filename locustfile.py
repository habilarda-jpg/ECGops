"""Load test of the OMI API (M7): users POST the 3 example ECGs in samples/ to /predict.

Install Locust once (`uv sync --group load`), start only the API (`docker compose up -d api`),
then run headless, for example:

    uv run --group load locust -f locustfile.py --host http://localhost:8000 --headless \
        -u 10 -r 2 -t 2m --csv reports/load_test/locust

Each user waits 0.5-2 s between requests and picks one of the 3 sample files at random.
Every response is checked: HTTP 200 and a P(OMI) between 0 and 1.
"""

from __future__ import annotations

import random
from pathlib import Path

from locust import HttpUser, between, task

SAMPLES_DIR = Path(__file__).parent / "samples"
SAMPLES = {p.name: p.read_bytes() for p in sorted(SAMPLES_DIR.glob("*.med"))}
if len(SAMPLES) != 3:
    raise RuntimeError(f"expected the 3 example .med files in {SAMPLES_DIR}, found {len(SAMPLES)}")


class ClinicianUser(HttpUser):
    wait_time = between(0.5, 2.0)

    @task
    def predict(self) -> None:
        name, data = random.choice(list(SAMPLES.items()))
        files = {"file": (name, data, "application/octet-stream")}
        with self.client.post("/predict", files=files, name="/predict", catch_response=True) as r:
            if r.status_code != 200:
                r.failure(f"HTTP {r.status_code}: {r.text[:200]}")
                return
            p = r.json().get("p_omi")
            if not isinstance(p, float) or not 0.0 <= p <= 1.0:
                r.failure(f"bad p_omi {p!r}")
            else:
                r.success()
