# Load test of the OMI API (M7)

Date: 2026-12-20. Tool: Locust 2.48.0 (`locustfile.py`), headless, run from the host against the
`api` container from `docker compose up -d api` (no other service running).

    uv run --group load locust -f locustfile.py --host http://localhost:8000 --headless -u 10 -r 2 -t 2m --csv reports/load_test/locust

## Set-up

| Item | Value |
|---|---|
| Users | 10, spawned at 2 per second |
| Duration | 2 minutes |
| User behaviour | `POST /predict` with one of the 3 example ECGs in `samples/` (random), then wait 0.5 to 2 s |
| Checks per response | HTTP 200 and 0 <= `p_omi` <= 1 |
| Container | `ecgops-api:latest`, 1 uvicorn worker, `mem_limit: 1g`, CPU only, `OMP_NUM_THREADS=2` |
| Model | 3-member CNN ensemble (`fullA-s42`, `fullA-s1`, `fullA-s2`), loaded once at start-up |
| Host | Windows 11 laptop, 3.4 GB RAM, 4 logical CPUs, Docker Desktop (WSL 2) |

## Results (`reports/load_test/locust_stats.csv`, `Aggregated` row)

| Metric | Value |
|---|---|
| Requests | 640 |
| Failures | 0 (0.00%) |
| Throughput | 5.47 requests/s |
| Median response time | 250 ms |
| Average response time | 495 ms |
| p95 | 1,800 ms |
| p99 | 4,100 ms |
| Min / max | 63 ms / 4,681 ms |

Server side (`GET /metrics` after the run, including 4 manual requests before it): 644
predictions, mean inference time 335 ms (`ecgops_api_inference_latency_seconds` sum 215.7 s /
644), container memory 471 MiB of the 1 GiB limit, no errors. OMI decisions: 225 at W4 and 437
at W8 (the 3 examples are 1 OMI at both weights, 1 OMI only at W8, 1 no-OMI).

## Reading

- The service stays correct under load: every one of the 640 responses was a 200 with a valid
  P(OMI), and memory stays well under the 1 GiB limit.
- The median (250 ms) is the single-request inference time. The long tail (p95 1.8 s, p99 4.1 s)
  comes from queueing: one worker runs one forward pass of the 3 networks at a time, so when
  several of the 10 users send at once the later requests wait. The very first request after
  start-up is also slow (about 4.8 s, warm-up).
- 5.5 requests/s is far above what one clinical site would send (one ECG per patient). If more
  throughput were needed: more uvicorn workers (each holds its own copy of the ensemble, about
  400 MB), or batching concurrent requests into one forward pass.
- Start-up takes about 2.5 minutes in the container on this laptop (importing torch and reading
  the weights from the Windows bind mount). The healthcheck's start period was 60 s then, so
  Docker briefly reported the container `unhealthy` before it turned `healthy`; it is now
  180 s (`docker-compose.yml` and `api.dockerfile`).

Raw files: `reports/load_test/locust_stats.csv`, `locust_stats_history.csv`,
`locust_failures.csv` (empty), `locust_exceptions.csv` (empty).
