"""Log the research results of the OMI package to MLflow as run "research-summary".

``uv run research-summary`` reads artifacts/omi_package/reference/ and logs, without any
training or inference:

- final_config.json: TEST_INT AUC (all, STEMI, NSTEMI), W4/W8 threshold metrics, referral
  errors of the final ensemble (metrics ``final_*``);
- platform_exp.json: hidden-label platform results per experiment and W (``platform_*``);
- exp_summary.csv: mean / std over seeds of every research experiment (``exp_<name>_*``);
- the three files themselves as artifacts (``reference/``).
"""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path
from typing import Any

import hydra
import pandas as pd
from omegaconf import DictConfig

from ecgops.tracking import ExperimentTracker
from ecgops.utils import CONFIG_DIR, abs_path, flatten_dict, setup_logging

log = logging.getLogger(__name__)

REFERENCE_FILES = ("final_config.json", "platform_exp.json", "exp_summary.csv")


def _numeric(flat: dict[str, Any], prefix: str) -> dict[str, float]:
    """Finite numbers of a flat dict as metrics named <prefix>_<key> (dots -> underscores)."""
    out = {}
    for key, value in flat.items():
        if isinstance(value, bool) or not isinstance(value, int | float):
            continue
        if math.isfinite(value):
            out[f"{prefix}_{key.replace('.', '_')}"] = float(value)
    return out


def exp_summary_metrics(path: Path) -> dict[str, float]:
    """exp_summary.csv (2-row header: metric, statistic) -> exp_<exp>_<metric>_<mean|std>."""
    table = pd.read_csv(path, header=[0, 1], index_col=0)
    metrics: dict[str, float] = {}
    for exp, row in table.iterrows():
        for (metric, stat), value in row.items():
            if stat in ("mean", "std") and pd.notna(value):
                name = f"exp_{exp}_{metric}_{stat}".replace("-", "_")
                metrics[name] = float(value)
    return metrics


def research_metrics(ref_dir: Path) -> tuple[dict[str, Any], dict[str, float]]:
    """Params and metrics of the package reference folder."""
    final = json.loads((ref_dir / "final_config.json").read_text())
    platform = json.loads((ref_dir / "platform_exp.json").read_text())
    table = pd.read_csv(ref_dir / "exp_summary.csv", header=[0, 1], index_col=0)
    params = {
        "experiments": ",".join(map(str, table.index)),
        "final_thresholds": ",".join(
            f"{k}={v['threshold']:.6f}"
            for k, v in final.items()
            if isinstance(v, dict) and "threshold" in v
        ),
        "platform_experiments": ",".join(platform),
    }
    metrics = _numeric(flatten_dict(final), "final")
    metrics |= _numeric(flatten_dict(platform), "platform")
    metrics |= exp_summary_metrics(ref_dir / "exp_summary.csv")
    return params, metrics


@hydra.main(config_path=str(CONFIG_DIR), config_name="config", version_base="1.3")
def main(cfg: DictConfig) -> None:
    """Entry point for the ``research-summary`` console script."""
    setup_logging()
    ref_dir = abs_path(cfg.package_dir) / "reference"
    params, metrics = research_metrics(ref_dir)
    log.info("%d metrics from %s", len(metrics), ref_dir)
    with ExperimentTracker(cfg, run_name="research-summary", run_type="research") as tracker:
        if not tracker.use_mlflow and not tracker.use_wandb:
            log.warning("No tracking backend available; nothing logged.")
        tracker.log_params(params)
        tracker.log_metrics(metrics)
        for name in REFERENCE_FILES:
            tracker.log_artifact(ref_dir / name, "reference")
        tracker.set_tags({"source": "artifacts/omi_package/reference"})


if __name__ == "__main__":
    main()
