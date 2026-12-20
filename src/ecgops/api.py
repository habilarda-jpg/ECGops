"""FastAPI service of the OMI ensemble (M7) with the web page and monitoring (M8).

Run it locally with ``uv run serve`` and open http://127.0.0.1:8000 (web page) or
http://127.0.0.1:8000/docs (Swagger). In Docker: ``docker compose up -d api``.

The ensemble (artifacts/omi_package, the 3 members of model_card.json) is loaded once at
startup. A decision with cost weight W is "OMI" when P(OMI) >= 1 / (1 + W): W4 (threshold
0.200) is the standard setting, W8 (0.111) the high-sensitivity one. Weights, paths and
limits come from the Hydra config (configs/config.yaml, ``evaluation.weights`` and ``api``).

Endpoints
---------
GET  /                  web page (src/ecgops/web/)
GET  /health            model status, members and the decision thresholds
POST /predict           one .med file (multipart field ``file``) -> P(OMI) and decisions
POST /predict/batch     several .med files (multipart field ``files``)
GET  /samples           the example ECGs offered by the page (samples/samples.json)
GET  /samples/{name}    one example .med file
GET  /metrics           Prometheus metrics

Environment: ECGOPS_PACKAGE_DIR, ECGOPS_PREDICTION_LOG and ECGOPS_SAMPLES_DIR override the
config paths; ECGOPS_API_HOST / ECGOPS_API_PORT are used by ``uv run serve``.
"""

from __future__ import annotations

import json
import logging
import os
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Any, Protocol

import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from hydra import compose, initialize_config_dir
from omegaconf import DictConfig
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, Field

from ecgops.data import LEADS, MedFormat, med_nbytes, median_from_bytes
from ecgops.ensemble import OMIEnsemble, threshold_for
from ecgops.monitoring import ApiMetrics, PredictionLog, lead_stats
from ecgops.utils import CONFIG_DIR, abs_path

log = logging.getLogger(__name__)

WEB_DIR = Path(__file__).parent / "web"
SAMPLES_MANIFEST = "samples.json"

OMI_MESSAGE = "Findings suggest acute coronary occlusion (OMI) — consider urgent angiography."
NO_OMI_MESSAGE = "No OMI pattern detected — continue standard evaluation."
SUPPORT_NOTE = "Decision support: the result supports, and does not replace, clinical judgment."


class Predictor(Protocol):
    """Anything with the OMIEnsemble interface: (N, leads, samples) float32 -> P(OMI) (N,)."""

    def predict_proba(self, x: np.ndarray) -> np.ndarray: ...


# ----------------------------------------------------------------------------- schemas


class Decision(BaseModel):
    weight: str = Field(description="Cost weight name, e.g. W4")
    w: float = Field(description="Cost weight W (a missed OMI costs W false alarms)")
    threshold: float = Field(description="Decision threshold 1 / (1 + W)")
    omi: bool = Field(description="True when P(OMI) >= threshold")


class Prediction(BaseModel):
    file: str
    p_omi: float = Field(description="Ensemble probability of OMI, 0..1")
    decision: Decision = Field(description="The decision at the requested weight (default W4)")
    decisions: list[Decision] = Field(description="The decision at every configured weight")
    message: str
    latency_ms: float = Field(description="Server time for this ECG (parsing + model), in ms")


class BatchPrediction(BaseModel):
    count: int
    latency_ms: float = Field(description="Server time for the whole batch, in ms")
    predictions: list[Prediction]
    note: str = SUPPORT_NOTE


class SinglePrediction(Prediction):
    note: str = SUPPORT_NOTE


# ----------------------------------------------------------------------------- state


@dataclass
class ApiState:
    cfg: DictConfig
    fmt: MedFormat
    weights: dict[str, float]  # {"W4": 4.0, "W8": 8.0}
    default_weight: str
    max_batch_files: int
    package_dir: Path
    samples_dir: Path
    prediction_log: PredictionLog
    metrics: ApiMetrics = field(default_factory=ApiMetrics)
    predictor: Predictor | None = None
    members: list[str] = field(default_factory=list)
    started: float = field(default_factory=time.time)


def weight_name(w: float) -> str:
    return f"W{w:g}"


def load_config(overrides: list[str] | None = None) -> DictConfig:
    """Compose configs/config.yaml; ECGOPS_* environment variables override the paths."""
    env = {
        "ECGOPS_PACKAGE_DIR": "package_dir",
        "ECGOPS_PREDICTION_LOG": "api.prediction_log",
        "ECGOPS_SAMPLES_DIR": "api.samples_dir",
    }
    extra = [f"{key}={os.environ[var]}" for var, key in env.items() if os.environ.get(var)]
    with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base="1.3"):
        return compose(config_name="config", overrides=[*extra, *(overrides or [])])


def make_state(cfg: DictConfig) -> ApiState:
    weights = {weight_name(float(w)): float(w) for w in cfg.evaluation.weights}
    default = weight_name(float(cfg.api.default_weight))
    if default not in weights:
        raise ValueError(f"api.default_weight {default} is not in evaluation.weights {weights}")
    return ApiState(
        cfg=cfg,
        fmt=MedFormat.from_cfg(cfg.data),
        weights=weights,
        default_weight=default,
        max_batch_files=int(cfg.api.max_batch_files),
        package_dir=abs_path(cfg.package_dir),
        samples_dir=abs_path(cfg.api.samples_dir),
        prediction_log=PredictionLog(abs_path(cfg.api.prediction_log)),
    )


def load_ensemble(state: ApiState) -> OMIEnsemble:
    cfg = state.cfg
    return OMIEnsemble.from_package(
        state.package_dir,
        cfg.model,
        batch_size=int(cfg.inference.batch_size),
        device=str(cfg.inference.device),
        fmt=state.fmt,
    )


# ----------------------------------------------------------------------------- helpers


def read_upload(upload: UploadFile, fmt: MedFormat) -> np.ndarray:
    """Validate one uploaded .med file and return it as (n_leads, n_samples) float32 mV."""
    name = upload.filename or ""
    expected = med_nbytes(fmt)
    if not name:
        raise HTTPException(400, "No file name: upload a .med file in the field 'file'.")
    if Path(name).suffix.lower() != ".med":
        raise HTTPException(
            415,
            f"{name}: unsupported file type. Expected a .med median beat (int16 little-endian, "
            f"{fmt.n_samples} samples x {fmt.n_leads} leads).",
        )
    data = upload.file.read(expected + 1)
    if not data:
        raise HTTPException(400, f"{name}: the file is empty.")
    if len(data) != expected:
        size = f"more than {expected}" if len(data) > expected else str(len(data))
        raise HTTPException(
            422,
            f"{name}: wrong size, {size} bytes. A .med median beat has exactly {expected} bytes "
            f"({fmt.n_samples} samples x {fmt.n_leads} leads x int16).",
        )
    return median_from_bytes(data, fmt, source=name)


def resolve_weight(state: ApiState, weight: str | None) -> str:
    if weight is None:
        return state.default_weight
    key = weight.upper() if weight.upper().startswith("W") else f"W{weight}"
    if key not in state.weights:
        allowed = ", ".join(state.weights)
        raise HTTPException(422, f"Unknown weight {weight!r}; use one of {allowed}.")
    return key


def decisions_for(state: ApiState, p: float) -> list[Decision]:
    out = []
    for name, w in state.weights.items():
        thr = threshold_for(w)
        out.append(Decision(weight=name, w=w, threshold=thr, omi=bool(float(p) >= thr)))
    return out


def get_state(request: Request) -> ApiState:
    state: ApiState = request.app.state.api
    return state


def get_predictor(state: ApiState) -> Predictor:
    if state.predictor is None:
        raise HTTPException(503, "The model is not loaded yet.")
    return state.predictor


def score(
    state: ApiState, names: list[str], x: np.ndarray, weight: str, endpoint: str, t0: float
) -> tuple[list[Prediction], float]:
    """Run the model on (N, leads, samples), log + count every prediction, build the results."""
    predictor = get_predictor(state)
    t_model = time.perf_counter()
    p = np.asarray(predictor.predict_proba(x), dtype=np.float64)
    state.metrics.inference_latency.observe(time.perf_counter() - t_model)
    total_ms = (time.perf_counter() - t0) * 1000
    per_item_ms = total_ms / len(names)
    results = []
    for i, name in enumerate(names):
        decisions = decisions_for(state, p[i])
        chosen = next(d for d in decisions if d.weight == weight)
        state.metrics.predictions.inc()
        for d in decisions:
            if d.omi:
                state.metrics.omi_decisions.labels(weight=d.weight).inc()
        state.prediction_log.write(
            file_name=name,
            p_omi=p[i],
            decisions={d.weight: d.omi for d in decisions},
            latency_ms=per_item_ms,
            stats=lead_stats(x[i]),
            endpoint=endpoint,
        )
        results.append(
            Prediction(
                file=name,
                p_omi=float(p[i]),
                decision=chosen,
                decisions=decisions,
                message=OMI_MESSAGE if chosen.omi else NO_OMI_MESSAGE,
                latency_ms=round(per_item_ms, 3),
            )
        )
    return results, total_ms


def read_samples(samples_dir: Path) -> list[dict[str, Any]]:
    manifest = samples_dir / SAMPLES_MANIFEST
    if not manifest.is_file():
        return []
    samples: list[dict[str, Any]] = json.loads(manifest.read_text(encoding="utf-8"))
    return [s for s in samples if (samples_dir / s["file"]).is_file()]


# ----------------------------------------------------------------------------- app


def create_app(cfg: DictConfig | None = None, predictor: Predictor | None = None) -> FastAPI:
    """Build the app. Without ``predictor`` the package ensemble is loaded at startup."""
    state = make_state(cfg if cfg is not None else load_config())

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if not logging.getLogger().handlers:
            logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
        if predictor is not None:
            state.predictor = predictor
            state.members = list(getattr(predictor, "member_names", []))
        else:
            ensemble = load_ensemble(state)
            state.predictor, state.members = ensemble, ensemble.member_names
        log.info("OMI API ready: %d members, weights %s", len(state.members), state.weights)
        yield

    app = FastAPI(
        title="ECGops OMI decision support",
        description="P(OMI) from a 12-lead median beat (.med) with the 3-member CNN ensemble.",
        version="0.2.0",
        lifespan=lifespan,
    )
    app.state.api = state
    app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")

    @app.middleware("http")
    async def prometheus_middleware(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        t0 = time.perf_counter()
        status = 500
        try:
            response = await call_next(request)
            status = response.status_code
            return response
        finally:
            route = request.scope.get("route")
            endpoint = str(getattr(route, "path", "unmatched"))
            state.metrics.requests.labels(endpoint, request.method, str(status)).inc()
            state.metrics.latency.labels(endpoint).observe(time.perf_counter() - t0)
            if status >= 400:
                state.metrics.errors.labels(endpoint, str(status)).inc()

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(WEB_DIR / "index.html")

    @app.get("/health")
    def health(request: Request) -> dict[str, Any]:
        st = get_state(request)
        return {
            "status": "ok" if st.predictor is not None else "loading",
            "model": "OMI ensemble (BaselineCNN)",
            "members": st.members,
            "default_weight": st.default_weight,
            "weights": [
                {"weight": k, "w": w, "threshold": threshold_for(w)} for k, w in st.weights.items()
            ],
            "input": {
                "format": ".med, int16 little-endian microvolts, samples x leads interleaved",
                "n_samples": st.fmt.n_samples,
                "n_leads": st.fmt.n_leads,
                "bytes": med_nbytes(st.fmt),
                "leads": list(LEADS),
            },
            "max_batch_files": st.max_batch_files,
            "uptime_s": round(time.time() - st.started, 1),
        }

    @app.post("/predict", response_model=SinglePrediction)
    def predict(
        request: Request,
        file: Annotated[UploadFile, File(description="One .med median beat (12000 bytes)")],
        weight: Annotated[str | None, Query(description="Decision weight: W4 or W8")] = None,
    ) -> SinglePrediction:
        st = get_state(request)
        t0 = time.perf_counter()
        key = resolve_weight(st, weight)
        x = read_upload(file, st.fmt)
        name = file.filename or "upload.med"
        results, _ = score(st, [name], x[None], key, "/predict", t0)
        return SinglePrediction(**results[0].model_dump())

    @app.post("/predict/batch", response_model=BatchPrediction)
    def predict_batch(
        request: Request,
        files: Annotated[list[UploadFile], File(description="Several .med median beats")],
        weight: Annotated[str | None, Query(description="Decision weight: W4 or W8")] = None,
    ) -> BatchPrediction:
        st = get_state(request)
        t0 = time.perf_counter()
        key = resolve_weight(st, weight)
        if len(files) > st.max_batch_files:
            raise HTTPException(
                413, f"Too many files ({len(files)}); the limit is {st.max_batch_files}."
            )
        x = np.stack([read_upload(f, st.fmt) for f in files])
        names = [f.filename or f"upload-{i}.med" for i, f in enumerate(files)]
        results, total_ms = score(st, names, x, key, "/predict/batch", t0)
        return BatchPrediction(
            count=len(results), latency_ms=round(total_ms, 3), predictions=results
        )

    @app.get("/samples")
    def samples(request: Request) -> list[dict[str, Any]]:
        return read_samples(get_state(request).samples_dir)

    @app.get("/samples/{name}", include_in_schema=False)
    def sample_file(name: str, request: Request) -> FileResponse:
        st = get_state(request)
        known = {s["file"] for s in read_samples(st.samples_dir)}
        if name not in known:  # only the listed files: no path traversal
            raise HTTPException(404, f"Unknown sample {name!r}.")
        return FileResponse(
            st.samples_dir / name, media_type="application/octet-stream", filename=name
        )

    @app.get("/metrics", include_in_schema=False)
    def metrics(request: Request) -> Response:
        return Response(
            generate_latest(get_state(request).metrics.registry), media_type=CONTENT_TYPE_LATEST
        )

    return app


app = create_app()


def serve() -> None:
    """``uv run serve``: run the API with uvicorn (127.0.0.1:8000 unless ECGOPS_API_* say so)."""
    import uvicorn

    host = os.environ.get("ECGOPS_API_HOST", "127.0.0.1")
    port = int(os.environ.get("ECGOPS_API_PORT", "8000"))
    uvicorn.run("ecgops.api:app", host=host, port=port, log_level="info")
