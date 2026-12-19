"""Verify the ported OMI ensemble against the research package (``uv run evaluate-omi``).

(a) TEST_INT (461 ECGs, labelled): AUC and sens / spec / PPV / NPV / acc / F1 at each W.
(b) test.csv (1,995 ECGs, hidden labels): P(OMI) plus 0/1 submission files in platform format
    (ecg_row_record, ecg_med_record, OMI; test.csv row order), one per W, in ``evaluate.out_dir``.
(c) Comparison with artifacts/omi_package/reference/: AUC difference, max |p difference| and the
    number of differing decisions.
Everything goes to reports/omi_verification.json; the process exits with 1 if a check fails.
Expected values come from the package (model_card.json, reference/), never from the config.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import hydra
import numpy as np
import pandas as pd
from loguru import logger
from omegaconf import DictConfig

from ecgops.omi.chongqing import read_balanced_list, split_frame
from ecgops.omi.ensemble import (
    OMIEnsemble,
    decide,
    load_model_card,
    safe_auc,
    threshold_metrics,
)
from ecgops.tracking import ExperimentTracker
from ecgops.utils import CONFIG_DIR, abs_path, setup_logging


def _aligned(ours: pd.Series, reference: pd.Series, what: str) -> None:
    if not np.array_equal(ours.to_numpy(), reference.to_numpy()):
        raise ValueError(f"{what}: rows do not match the reference file (order or ECG ids)")


def verify(cfg: DictConfig) -> dict[str, Any]:
    """Run (a)-(c) and return the report (also written to ``evaluate.report``)."""
    package_dir = abs_path(cfg.paths.package_dir)
    ref_dir = package_dir / "reference"
    med_dir = abs_path(cfg.paths.med_dir)
    out_dir = abs_path(cfg.evaluate.out_dir)
    weights = [int(w) for w in cfg.inference.weights]
    card = load_model_card(package_dir)

    # Loading raises if any state_dict does not match BaselineCNN exactly (strict=True).
    ensemble = OMIEnsemble.from_package(
        package_dir, device=cfg.inference.device, batch_size=cfg.inference.batch_size
    )

    # (a) TEST_INT
    test_int = split_frame(read_balanced_list(abs_path(cfg.paths.balanced_list)), "test_int")
    p_int = ensemble.predict_med_files(med_dir, test_int["ecg_med_record"].tolist())
    y_int = test_int["OMI"].to_numpy()
    auc = safe_auc(y_int, p_int)
    test_int_metrics = {f"W{w}": threshold_metrics(y_int, p_int, w) for w in weights}

    # (b) test.csv
    test_csv = pd.read_csv(abs_path(cfg.paths.test_csv))
    p_csv = ensemble.predict_med_files(med_dir, test_csv["ecg_med_record"].tolist())
    out_dir.mkdir(parents=True, exist_ok=True)
    ids = test_csv[["ecg_row_record", "ecg_med_record"]]
    ids.assign(p_omi_ensemble=np.round(p_csv, 6)).to_csv(
        out_dir / "test_csv_probs.csv", index=False
    )
    decisions = {}
    for w in weights:
        decisions[w] = decide(p_csv, w)
        ids.assign(OMI=decisions[w]).to_csv(out_dir / f"submission_W{w}.csv", index=False)

    # (c) comparison with the reference outputs
    ref_int = pd.read_csv(ref_dir / "test_int_ensemble_probs.csv")
    ref_csv = pd.read_csv(ref_dir / "test_csv_ensemble_probs.csv")
    _aligned(test_int["ecg_med_record"], ref_int["ecg_med_record"], "TEST_INT")
    _aligned(test_csv["ecg_med_record"], ref_csv["ecg_med_record"], "test.csv")
    ref_auc = json.loads((ref_dir / "final_config.json").read_text())["auc"]
    expected_auc = float(card["expected"]["test_int_auc"])
    dp_int = float(np.abs(p_int - ref_int["p_omi_ensemble"].to_numpy()).max())
    dp_csv = float(np.abs(p_csv - ref_csv["p_omi_ensemble"].to_numpy()).max())

    tol = cfg.evaluate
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
    report_path = abs_path(cfg.evaluate.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, default=float))
    return report


def print_summary(report: dict[str, Any]) -> None:
    ti = report["test_int"]
    print(f"\nTEST_INT (n={ti['n']}, {ti['n_omi']} OMI)  AUC {ti['auc']:.4f}")
    print(
        f"{'':4} {'thr':>7} {'called':>6} {'sens':>6} {'spec':>6} {'PPV':>6} {'NPV':>6} "
        f"{'acc':>6} {'F1':>6}"
    )
    for key in (k for k in ti if k.startswith("W")):
        m = ti[key]
        print(
            f"{key:4} {m['threshold']:7.4f} {m['called']:6d} {m['sens']:6.4f} {m['spec']:6.4f} "
            f"{m['ppv']:6.4f} {m['npv']:6.4f} {m['acc']:6.4f} {m['f1']:6.4f}"
        )
    print(f"\n{'check':22} {'value':42} {'target':32} ok")
    for name, c in report["checks"].items():
        value = c["value"]
        shown = f"{value:.3g}" if isinstance(value, float) else str(value)
        print(f"{name:22} {shown[:42]:42} {c['target']:32} {'PASS' if c['ok'] else 'FAIL'}")
    print(f"\nALL CHECKS {'PASS' if report['all_ok'] else 'FAIL'}\n")


@hydra.main(config_path=str(CONFIG_DIR), config_name="omi", version_base="1.3")
def main(cfg: DictConfig) -> None:
    """Entry point for the ``evaluate-omi`` console script."""
    setup_logging()
    report = verify(cfg)
    print_summary(report)
    report_path = Path(abs_path(cfg.evaluate.report))
    logger.info("Wrote {} and {}", report_path, abs_path(cfg.evaluate.out_dir))

    with ExperimentTracker(cfg, run_name="evaluate-omi", run_type="evaluation") as tracker:
        ti = report["test_int"]
        metrics = {"test_int_auc": ti["auc"]}
        for key in (k for k in ti if k.startswith("W")):
            metrics |= {f"test_int_{key}_{m}": ti[key][m] for m in ("sens", "spec", "ppv", "f1")}
        metrics |= {
            k: report["comparison"][k] for k in ("test_int_max_abs_dp", "test_csv_max_abs_dp")
        }
        tracker.log_metrics(metrics)
        tracker.log_artifact(report_path)
    if not report["all_ok"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
