"""The OMI ensemble as an MLflow pyfunc model, registered as ``ecg-omi-ensemble``.

The pyfunc model carries the three package state_dicts and model_card.json as MLflow artifacts
and the ecgops package as code, so ``mlflow.pyfunc.load_model("models:/ecg-omi-ensemble/...")``
rebuilds the BaselineCNN members (strict state_dict load) and returns the ensemble P(OMI).

Input: float32 tensor (N, 12, 500): median beats in mV (``ecgops.data.load_median`` output).
Output: float32 vector (N,): mean softmax[:, 1] of the members.

``uv run registry-check`` proves the registered model works: it loads it from the registry and
predicts TEST_INT (batch by batch) and checks the AUC against model_card.json.
"""

from __future__ import annotations

import logging
import os
import tempfile
from pathlib import Path
from typing import Any

import hydra
import mlflow
import numpy as np
from mlflow.models import infer_signature
from mlflow.pyfunc import PythonModel
from omegaconf import DictConfig

import ecgops
from ecgops.data import (
    MedFormat,
    iter_median_batches,
    load_medians,
    read_balanced_list,
    split_frame,
)
from ecgops.ensemble import OMIEnsemble, load_model_card, safe_auc
from ecgops.utils import CONFIG_DIR, abs_path, setup_logging

log = logging.getLogger(__name__)

MODEL_CONFIG_KEYS = ("in_len", "n_classes", "p_drop")


class OMIEnsembleModel(PythonModel):
    """pyfunc wrapper: loads the member state_dicts in ``load_context``, averages P(OMI)."""

    def load_context(self, context: Any) -> None:
        cfg = context.model_config
        self.ensemble = OMIEnsemble.from_package(
            context.artifacts["package"],  # <package>/models/{model_card.json, *.pt}
            {k: cfg[k] for k in MODEL_CONFIG_KEYS},
            batch_size=int(cfg["batch_size"]),
            device=str(cfg["device"]),
            fmt=MedFormat(int(cfg["in_len"]), int(cfg["n_leads"]), float(cfg["clip_mv"])),
        )

    def predict(self, context: Any, model_input: Any, params: dict[str, Any] | None = None) -> Any:
        x = np.asarray(model_input, dtype=np.float32)
        if x.ndim == 2:  # a single ECG (12, 500)
            x = x[None]
        return self.ensemble.predict_proba(x).astype(np.float32)


def stage_package(package_dir: str | Path, dest: Path) -> Path:
    """Copy model_card.json and the member .pt files to <dest>/models/ (package layout)."""
    src = Path(package_dir) / "models"
    (dest / "models").mkdir(parents=True)
    card = load_model_card(package_dir)
    for name in ["model_card.json", *card["members"]]:
        # Plain read/write (a few MB each), not shutil.copyfile: its sendfile() fails with
        # ENOMEM on Docker Desktop bind mounts when the VM is short of memory.
        (dest / "models" / name).write_bytes((src / name).read_bytes())
    return dest


def model_config_from(cfg: DictConfig) -> dict[str, Any]:
    """The pyfunc ``model_config``: architecture, .med format and CPU batch inference."""
    return {
        **{k: cfg.model[k] for k in MODEL_CONFIG_KEYS},  # interpolations resolved on access
        "n_leads": int(cfg.data.n_leads),
        "clip_mv": float(cfg.data.clip_mv),
        "batch_size": int(cfg.inference.batch_size),
        "device": "cpu",
    }


def log_ensemble_model(
    cfg: DictConfig, input_example: np.ndarray, registered_model_name: str | None
) -> Any:
    """Log the ensemble as a pyfunc model in the active run (and register it if a name is given).

    Only model_card.json and the member weights are logged (one ``package`` directory
    artifact), plus the ecgops source as code, so the model loads without the repo.
    """
    model_config = model_config_from(cfg)
    example = np.ascontiguousarray(input_example, dtype=np.float32)
    with tempfile.TemporaryDirectory() as tmp:
        staged = stage_package(abs_path(cfg.package_dir), Path(tmp) / "package")
        # Signature from a real prediction of the same ensemble on the input example.
        ensemble = OMIEnsemble.from_package(staged, model_config, batch_size=32, device="cpu")
        signature = infer_signature(example, ensemble.predict_proba(example).astype(np.float32))
        info = mlflow.pyfunc.log_model(
            name="model",
            python_model=OMIEnsembleModel(),
            artifacts={"package": str(staged)},
            model_config=model_config,
            code_paths=[str(Path(ecgops.__file__).parent)],
            signature=signature,
            input_example=example,
            pip_requirements=pip_requirements(),
            registered_model_name=registered_model_name,
        )
    log.info("Logged pyfunc model %s (registered as %s)", info.model_uri, registered_model_name)
    return info


def pip_requirements() -> list[str]:
    """Pinned runtime requirements of the pyfunc model (no slow dependency inference)."""
    import hydra as hydra_pkg
    import pandas as pd
    import sklearn
    import torch

    def base(version: str) -> str:
        return version.split("+")[0]  # 2.15.0+cpu -> 2.15.0

    return [
        f"mlflow=={mlflow.__version__}",
        f"torch=={base(torch.__version__)}",
        f"numpy=={np.__version__}",
        f"pandas=={pd.__version__}",
        f"scikit-learn=={sklearn.__version__}",
        f"hydra-core=={hydra_pkg.__version__}",
    ]


def example_input(cfg: DictConfig, n: int = 3) -> np.ndarray:
    """(n, 12, 500) median beats of the first TEST_INT ECGs: the registered input_example."""
    test_int = split_frame(read_balanced_list(abs_path(cfg.data.balanced_list)), "test_int")
    names = test_int["ecg_med_record"].head(n).tolist()
    return load_medians(abs_path(cfg.data.med_dir), names, MedFormat.from_cfg(cfg.data))


def check_registered_model(cfg: DictConfig, model_uri: str) -> dict[str, Any]:
    """Load ``model_uri`` through MLflow and score TEST_INT batch by batch; return the result."""
    # On Windows the proxied multipart download of large artifacts fails; plain download works.
    os.environ.setdefault("MLFLOW_ENABLE_PROXY_MULTIPART_DOWNLOAD", "false")
    mlflow.set_tracking_uri(cfg.tracking.mlflow.tracking_uri)
    model = mlflow.pyfunc.load_model(model_uri)
    log.info("Loaded %s (run %s)", model_uri, model.metadata.run_id)

    test_int = split_frame(read_balanced_list(abs_path(cfg.data.balanced_list)), "test_int")
    batches = iter_median_batches(
        abs_path(cfg.data.med_dir),
        test_int["ecg_med_record"].tolist(),
        int(cfg.inference.batch_size),
        MedFormat.from_cfg(cfg.data),
    )
    p = np.concatenate([np.asarray(model.predict(b)).reshape(-1) for b in batches])
    y = test_int["OMI"].to_numpy()
    auc = safe_auc(y, p)
    expected = float(load_model_card(abs_path(cfg.package_dir))["expected"]["test_int_auc"])
    ok = abs(auc - expected) <= float(cfg.evaluation.auc_tolerance)
    return {"model_uri": model_uri, "n": len(y), "auc": auc, "expected_auc": expected, "ok": ok}


def registry_uri(name: str, version: str | int | None = None) -> str:
    return f"models:/{name}/{version if version is not None else 'latest'}"


@hydra.main(config_path=str(CONFIG_DIR), config_name="config", version_base="1.3")
def main(cfg: DictConfig) -> None:
    """``uv run registry-check [+version=N]``: registry model -> TEST_INT AUC (exit 1 if off)."""
    setup_logging()
    name = str(cfg.tracking.mlflow.registered_model_name)
    uri = registry_uri(name, cfg.get("version"))
    result = check_registered_model(cfg, uri)
    log.info(
        "%s: TEST_INT n=%d AUC %.4f (expected %.4f) -> %s",
        uri, result["n"], result["auc"], result["expected_auc"], "PASS" if result["ok"] else "FAIL",
    )  # fmt: skip
    if not result["ok"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
