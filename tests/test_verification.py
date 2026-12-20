"""Full port verification on the real data (local only; skipped without ``dvc pull``).

Same run as ``uv run evaluate``, but written to tmp_path: TEST_INT AUC 0.8800, probabilities
within 1e-4 of the package reference, W4 253 / W8 569 called OMI with 0 differences.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from ecgops.evaluate import verify


@pytest.mark.requires_data
def test_ensemble_reproduces_package_reference(compose_cfg, tmp_path: Path) -> None:
    cfg = compose_cfg(
        [
            f"evaluation.out_dir={(tmp_path / 'omi').as_posix()}",
            f"evaluation.report={(tmp_path / 'verification.json').as_posix()}",
            "tracking.mlflow.enabled=false",
        ]
    )
    report = verify(cfg)
    failed = [k for k, c in report["checks"].items() if not c["ok"]]
    assert report["all_ok"], f"failed checks: {failed}"
    assert report["test_int"]["auc"] == pytest.approx(0.8800, abs=1e-3)
    comparison = report["comparison"]
    assert comparison["test_int_max_abs_dp"] < 1e-4
    assert comparison["test_csv_max_abs_dp"] < 1e-4
    assert (comparison["W4"]["called"], comparison["W4"]["n_differences"]) == (253, 0)
    assert (comparison["W8"]["called"], comparison["W8"]["n_differences"]) == (569, 0)
    assert {p.name for p in (tmp_path / "omi").iterdir()} == {
        "test_csv_probs.csv",
        "submission_W4.csv",
        "submission_W8.csv",
    }
