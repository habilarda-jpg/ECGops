"""Verify the ported OMI ensemble against the research package (``uv run evaluate``).

(a) TEST_INT (461 ECGs, labelled): AUC and sens / spec / PPV / NPV / acc / F1 at each W.
(b) test.csv (1,995 ECGs, hidden labels): P(OMI) plus 0/1 submission files in platform format
    (ecg_row_record, ecg_med_record, OMI; test.csv row order), one per W, in ``evaluation.out_dir``.
(c) Comparison with artifacts/omi_package/reference/: AUC difference, max |p difference| and the
    number of differing decisions.
Everything goes to reports/omi_verification.json; the process exits with 1 if a check fails.
Expected values come from the package (model_card.json, reference/), never from the config.
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from typing import Any

import hydra
import numpy as np
import pandas as pd
from omegaconf import DictConfig

from ecgops.data import MedFormat, read_balanced_list, split_frame
from ecgops.ensemble import (
    OMIEnsemble,
    decide,
    load_model_card,
    safe_auc,
    threshold_metrics,
)
from ecgops.registry import example_input, log_ensemble_model
from ecgops.tracking import ExperimentTracker
from ecgops.utils import CONFIG_DIR, abs_path, setup_logging

log = logging.getLogger(__name__)


def write_json(path: Path, data: dict[str, Any]) -> None:
    """Pretty JSON with LF line endings and a final newline (stable under the pre-commit hooks)."""
    text = json.dumps(data, indent=2, default=float) + "\n"
    path.write_text(text, encoding="utf-8", newline="\n")


def tracking_payload(report: dict[str, Any]) -> tuple[dict[str, Any], dict[str, float]]:
    """MLflow params and metrics of a verification report.

    Metrics: TEST_INT AUC and every threshold metric per W, the platform (test.csv) calls and
    their differences from the package reference, the max |p| differences and all_ok (0/1).
    """
    ti, comp = report["test_int"], report["comparison"]
    params = {"device": report["device"], "members": ",".join(report["members"])}
    metrics: dict[str, float] = {
        "test_int_auc": ti["auc"],
        "test_int_auc_difference": ti["auc_difference"],
        "test_int_max_abs_dp": comp["test_int_max_abs_dp"],
        "test_csv_max_abs_dp": comp["test_csv_max_abs_dp"],
        "all_checks_ok": float(report["all_ok"]),
    }
    for key in (k for k in ti if k.startswith("W")):
        metrics |= {f"test_int_{key}_{m}": float(v) for m, v in ti[key].items()}
        sub = comp[key]
        metrics |= {
            f"platform_{key}_called": sub["called"],
            f"platform_{key}_reference_called": sub["reference_called"],
            f"platform_{key}_n_differences": sub["n_differences"],
        }
    return params, metrics


def _aligned(ours: pd.Series, reference: pd.Series, what: str) -> None:
    if not np.array_equal(ours.to_numpy(), reference.to_numpy()):
        raise ValueError(f"{what}: rows do not match the reference file (order or ECG ids)")


def verify(cfg: DictConfig) -> dict[str, Any]:
    """Run (a)-(c) and return the report (also written to ``evaluation.report``)."""
    package_dir = abs_path(cfg.package_dir)
    ref_dir = package_dir / "reference"
    med_dir = abs_path(cfg.data.med_dir)
    out_dir = abs_path(cfg.evaluation.out_dir)
    weights = [int(w) for w in cfg.evaluation.weights]
    card = load_model_card(package_dir)

    # Loading raises if any state_dict does not match BaselineCNN exactly (strict=True).
    ensemble = OMIEnsemble.from_package(
        package_dir,
        cfg.model,
        batch_size=int(cfg.inference.batch_size),
        device=cfg.inference.device,
        fmt=MedFormat.from_cfg(cfg.data),
    )

    # (a) TEST_INT
    test_int = split_frame(read_balanced_list(abs_path(cfg.data.balanced_list)), "test_int")
    p_int = ensemble.predict_med_files(med_dir, test_int["ecg_med_record"].tolist())
    y_int = test_int["OMI"].to_numpy()
    auc = safe_auc(y_int, p_int)
    test_int_metrics = {f"W{w}": threshold_metrics(y_int, p_int, w) for w in weights}
    log.info("TEST_INT: %d ECGs (%d OMI), AUC %.4f", len(y_int), int(y_int.sum()), auc)

    # (b) test.csv
    test_csv = pd.read_csv(abs_path(cfg.data.test_csv))
    p_csv = ensemble.predict_med_files(med_dir, test_csv["ecg_med_record"].tolist())
    out_dir.mkdir(parents=True, exist_ok=True)
    ids = test_csv[["ecg_row_record", "ecg_med_record"]]
    ids.assign(p_omi_ensemble=np.round(p_csv, int(cfg.evaluation.prob_decimals))).to_csv(
        out_dir / "test_csv_probs.csv", index=False, lineterminator="\n"
    )
    decisions = {}
    for w in weights:
        decisions[w] = decide(p_csv, w)
        ids.assign(OMI=decisions[w]).to_csv(
            out_dir / f"submission_W{w}.csv", index=False, lineterminator="\n"
        )
        log.info("test.csv W%d: %d of %d called OMI", w, int(decisions[w].sum()), len(p_csv))
    log.info("Wrote test.csv probabilities and submissions to %s", out_dir)

    # (c) comparison with the reference outputs
    ref_int = pd.read_csv(ref_dir / "test_int_ensemble_probs.csv")
    ref_csv = pd.read_csv(ref_dir / "test_csv_ensemble_probs.csv")
    _aligned(test_int["ecg_med_record"], ref_int["ecg_med_record"], "TEST_INT")
    _aligned(test_csv["ecg_med_record"], ref_csv["ecg_med_record"], "test.csv")
    ref_auc = json.loads((ref_dir / "final_config.json").read_text())["auc"]
    expected_auc = float(card["expected"]["test_int_auc"])
    dp_int = float(np.abs(p_int - ref_int["p_omi_ensemble"].to_numpy()).max())
    dp_csv = float(np.abs(p_csv - ref_csv["p_omi_ensemble"].to_numpy()).max())

    tol = cfg.evaluation
    checks: dict[str, dict[str, Any]] = {
        "state_dicts_strict": {"value": ensemble.member_names, "target": "strict=True", "ok": True},
        "test_int_auc": {
            "value": auc,
            "target": f"{expected_auc} +- {tol.auc_tolerance}",
            "ok": abs(auc - expected_auc) <= tol.auc_tolerance,
        },
        "test_int_max_abs_dp": {
            "value": dp_int,
            "target": f"< {tol.prob_tolerance}",
            "ok": dp_int < tol.prob_tolerance,
        },
        "test_csv_max_abs_dp": {
            "value": dp_csv,
            "target": f"< {tol.prob_tolerance}",
            "ok": dp_csv < tol.prob_tolerance,
        },
    }
    submissions = {}
    for w in weights:
        ref_sub = pd.read_csv(ref_dir / f"submission_fullA_ens3_W{w}.csv")
        _aligned(test_csv["ecg_med_record"], ref_sub["ecg_med_record"], f"submission W{w}")
        ref_dec = ref_sub["OMI"].to_numpy()
        diff_idx = np.flatnonzero(decisions[w] != ref_dec)
        called = int(decisions[w].sum())
        expected_called = int(card["expected"][f"platform_W{w}"]["called"])
        allowed = int(tol.max_decision_diffs[f"W{w}"])
        submissions[f"W{w}"] = {
            "called": called,
            "reference_called": int(ref_dec.sum()),
            "model_card_called": expected_called,
            "n_differences": len(diff_idx),
            "differences": [
                {
                    "ecg_med_record": test_csv["ecg_med_record"].iloc[i],
                    "p": float(p_csv[i]),
                    "reference_p": float(ref_csv["p_omi_ensemble"].iloc[i]),
                    "ours": int(decisions[w][i]),
                    "reference": int(ref_dec[i]),
                }
                for i in diff_idx
            ],
        }
        checks[f"W{w}_decisions"] = {
            "value": f"{called} called, {len(diff_idx)} differences",
            "target": f"{expected_called} called, <= {allowed} differences",
            "ok": len(diff_idx) <= allowed and abs(called - expected_called) <= allowed,
        }

    report = {
        "device": str(ensemble.device),
        "members": ensemble.member_names,
        "test_int": {
            "n": len(y_int),
            "n_omi": int(y_int.sum()),
            "auc": auc,
            "reference_auc": ref_auc,
            "auc_difference": auc - ref_auc,
            **test_int_metrics,
        },
        "test_csv": {"n": len(p_csv), "files": sorted(p.name for p in out_dir.glob("*.csv"))},
        "comparison": {
            "test_int_max_abs_dp": dp_int,
            "test_csv_max_abs_dp": dp_csv,
            **submissions,
        },
        "checks": checks,
        "all_ok": all(c["ok"] for c in checks.values()),
    }
    report_path = abs_path(cfg.evaluation.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    write_json(report_path, report)
    log.info("Max |p - reference p|: TEST_INT %.2e, test.csv %.2e", dp_int, dp_csv)
    return report


def log_summary(report: dict[str, Any]) -> None:
    """Log the TEST_INT metrics and the check table."""
    ti = report["test_int"]
    log.info("TEST_INT (n=%d, %d OMI)  AUC %.4f", ti["n"], ti["n_omi"], ti["auc"])
    log.info(
        "%-4s %7s %6s %6s %6s %6s %6s %6s %6s",
        "", "thr", "called", "sens", "spec", "PPV", "NPV", "acc", "F1",
    )  # fmt: skip
    for key in (k for k in ti if k.startswith("W")):
        m = ti[key]
        log.info(
            "%-4s %7.4f %6d %6.4f %6.4f %6.4f %6.4f %6.4f %6.4f",
            key, m["threshold"], m["called"], m["sens"], m["spec"], m["ppv"], m["npv"],
            m["acc"], m["f1"],
        )  # fmt: skip
    log.info("%-22s %-42s %-32s %s", "check", "value", "target", "ok")
    for name, c in report["checks"].items():
        value = c["value"]
        shown = f"{value:.3g}" if isinstance(value, float) else str(value)
        status = "PASS" if c["ok"] else "FAIL"
        log.info("%-22s %-42s %-32s %s", name, shown[:42], c["target"], status)
    (log.info if report["all_ok"] else log.error)(
        "ALL CHECKS %s", "PASS" if report["all_ok"] else "FAIL"
    )


@hydra.main(config_path=str(CONFIG_DIR), config_name="config", version_base="1.3")
def main(cfg: DictConfig) -> None:
    """Entry point for the ``evaluate`` console script."""
    setup_logging()
    report = verify(cfg)
    log_summary(report)
    report_path = Path(abs_path(cfg.evaluation.report))
    log.info("Wrote %s and %s", report_path, abs_path(cfg.evaluation.out_dir))

    with ExperimentTracker(cfg, run_name="evaluate", run_type="evaluation") as tracker:
        params, metrics = tracking_payload(report)
        tracker.log_params(params)
        tracker.log_metrics(metrics)
        tracker.log_artifact(report_path, "verification")
        tracker.log_artifacts(abs_path(cfg.evaluation.out_dir), "platform")
        mlflow_cfg = cfg.tracking.mlflow
        if tracker.use_mlflow and mlflow_cfg.log_model:
            if report["all_ok"]:
                name = mlflow_cfg.registered_model_name if mlflow_cfg.register_model else None
                tracker.mlflow_call("log_model", log_ensemble_model, cfg, example_input(cfg), name)
            else:
                log.error("Checks failed: the ensemble is not logged or registered.")
    if not report["all_ok"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
