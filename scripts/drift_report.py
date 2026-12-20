"""Data drift report (M8): API inputs in logs/predictions.jsonl vs TEST_INT.

For every lead and every input statistic the API logs (mean / std / min / max, in mV) the
two-sample Kolmogorov-Smirnov test compares the logged ECGs with the TEST_INT ECGs (the
reference, computed here with the same ``lead_stats`` function). The P(OMI) distribution is
compared with the package's TEST_INT ensemble probabilities in the same way. A feature is
flagged when its p-value is below alpha / number of tests (Bonferroni).

    uv run python scripts/drift_report.py                       # logs/ -> reports/drift_report.md
    uv run python scripts/drift_report.py --log other.jsonl --alpha 0.01

Needs the TEST_INT median beats (data/raw/chongqing, ``dvc pull``). Light: numpy + scipy only.
"""

from __future__ import annotations

import argparse
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from hydra import compose, initialize_config_dir
from omegaconf import DictConfig
from scipy.stats import ks_2samp

from ecgops.data import LEADS, MedFormat, iter_median_batches, read_balanced_list, split_frame
from ecgops.ensemble import threshold_for
from ecgops.monitoring import STATS, lead_stats, read_prediction_log
from ecgops.utils import CONFIG_DIR, abs_path

MIN_RECORDS = 30  # below this the KS tests have little power: say so in the report


def stats_frame(stat_dicts: list[dict[str, dict[str, float]]]) -> pd.DataFrame:
    """One row per ECG, columns "<lead>_<stat>"."""
    return pd.DataFrame(
        [{f"{lead}_{s}": d[lead][s] for lead in LEADS for s in STATS} for d in stat_dicts]
    )


def reference_stats(cfg: DictConfig, batch_size: int = 32) -> pd.DataFrame:
    meta = read_balanced_list(abs_path(cfg.data.balanced_list))
    names = split_frame(meta, "test_int")["ecg_med_record"].tolist()
    fmt = MedFormat.from_cfg(cfg.data)
    stats = []
    for batch in iter_median_batches(abs_path(cfg.data.med_dir), names, batch_size, fmt):
        stats.extend(lead_stats(x) for x in batch)
    return stats_frame(stats)


def fmt_p(p: float) -> str:
    return f"{p:.2e}" if p < 1e-3 else f"{p:.3f}"


def build_report(
    current: pd.DataFrame,
    reference: pd.DataFrame,
    p_cur: np.ndarray,
    p_ref: np.ndarray,
    records: list[dict],
    alpha: float,
    weights: list[float],
    log_path: Path,
) -> tuple[str, int]:
    n_tests = len(LEADS) * len(STATS) + 1
    level = alpha / n_tests
    rows, drifted = [], []
    for lead in LEADS:
        cells = []
        lead_drift = []
        for s in STATS:
            col = f"{lead}_{s}"
            res = ks_2samp(reference[col], current[col])
            flag = res.pvalue < level
            if flag:
                lead_drift.append(s)
                drifted.append(col)
            cells.append(f"{res.statistic:.2f} ({fmt_p(res.pvalue)}){' **!**' if flag else ''}")
        rows.append(f"| {lead} | " + " | ".join(cells) + f" | {', '.join(lead_drift) or 'no'} |")

    p_res = ks_2samp(p_ref, p_cur)
    p_flag = p_res.pvalue < level
    if p_flag:
        drifted.append("p_omi")

    files = pd.Series([r["file"] for r in records])
    times = pd.to_datetime(pd.Series([r["timestamp"] for r in records]))
    latency = np.array([r["latency_ms"] for r in records], dtype=float)
    lines = [
        "# Data drift report",
        "",
        f"Generated {datetime.now(UTC):%Y-%m-%d %H:%M} UTC by `scripts/drift_report.py`.",
        "",
        "## Inputs",
        "",
        f"- Current: `{log_path.as_posix()}`, {len(records)} predictions from "
        f"{files.nunique()} distinct file names, {times.min():%Y-%m-%d %H:%M:%S} to "
        f"{times.max():%Y-%m-%d %H:%M:%S} UTC. Server latency per ECG: median "
        f"{np.median(latency):.1f} ms, p95 {np.percentile(latency, 95):.1f} ms.",
        f"- Reference: TEST_INT, {len(reference)} ECGs (input statistics computed here; P(OMI) "
        "from `artifacts/omi_package/reference/test_int_ensemble_probs.csv`).",
        f"- Test: two-sample Kolmogorov-Smirnov per feature, {n_tests} tests, flagged (**!**) "
        f"when p < {alpha} / {n_tests} = {level:.2e} (Bonferroni).",
        "",
    ]
    if len(records) < MIN_RECORDS or files.nunique() < MIN_RECORDS:
        lines += [
            f"> **Caution:** fewer than {MIN_RECORDS} predictions or distinct inputs. With so few "
            "different ECGs the current distribution is a handful of points, so a flag here "
            "says the traffic is not representative of TEST_INT rather than that the "
            "population changed.",
            "",
        ]
    verdict = (
        f"**Drift detected** in {len(drifted)} of {n_tests} features."
        if drifted
        else f"**No drift detected** ({n_tests} features)."
    )
    lines += ["## Summary", "", verdict, ""]

    def share(p: np.ndarray, w: float) -> str:
        return f"{100 * np.mean(p >= threshold_for(w)):.1f}%"

    lines += [
        "## P(OMI) distribution",
        "",
        "| | n | mean | median | p10 | p90 | "
        + " | ".join(f"OMI at W{w:g}" for w in weights)
        + " |",
        "|---|---|---|---|---|---|" + "---|" * len(weights),
    ]
    for name, p in [("Reference (TEST_INT)", p_ref), ("Current (API log)", p_cur)]:
        q10, q50, q90 = np.percentile(p, [10, 50, 90])
        lines.append(
            f"| {name} | {len(p)} | {p.mean():.3f} | {q50:.3f} | {q10:.3f} | {q90:.3f} | "
            + " | ".join(share(p, w) for w in weights)
            + " |"
        )
    lines += [
        "",
        f"KS statistic {p_res.statistic:.3f}, p = {fmt_p(p_res.pvalue)}"
        f"{': **drift**' if p_flag else ': no drift'}.",
        "",
        "## Input statistics per lead",
        "",
        "KS statistic D (p-value) of the per-ECG lead statistics (mV), current vs reference.",
        "",
        "| Lead | " + " | ".join(STATS) + " | Drift |",
        "|---|" + "---|" * len(STATS) + "---|",
        *rows,
        "",
        "## Mean of the lead statistics (mV): reference / current",
        "",
        "| Lead | " + " | ".join(STATS) + " |",
        "|---|" + "---|" * len(STATS),
    ]
    for lead in LEADS:
        cells = [
            f"{reference[f'{lead}_{s}'].mean():.3f} / {current[f'{lead}_{s}'].mean():.3f}"
            for s in STATS
        ]
        lines.append(f"| {lead} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n", len(drifted)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--log", default=None, help="predictions.jsonl (default: api config)")
    parser.add_argument("--out", default="reports/drift_report.md")
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("overrides", nargs="*", help="Hydra overrides, e.g. data.med_dir=...")
    args = parser.parse_args(argv)

    with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base="1.3"):
        cfg = compose(config_name="config", overrides=args.overrides)
    log_path = abs_path(args.log or cfg.api.prediction_log)
    records = read_prediction_log(log_path)
    if not records:
        print(f"No predictions in {log_path}", file=sys.stderr)
        return 1

    current = stats_frame([r["lead_stats"] for r in records])
    reference = reference_stats(cfg)
    ref_probs = pd.read_csv(abs_path(cfg.package_dir) / "reference" / "test_int_ensemble_probs.csv")
    report, n_drift = build_report(
        current,
        reference,
        np.array([r["p_omi"] for r in records], dtype=float),
        ref_probs["p_omi_ensemble"].to_numpy(dtype=float),
        records,
        args.alpha,
        [float(w) for w in cfg.evaluation.weights],
        log_path.relative_to(abs_path(".")) if log_path.is_relative_to(abs_path(".")) else log_path,
    )
    out = abs_path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(report, encoding="utf-8", newline="\n")
    print(f"Wrote {out}: {len(records)} predictions, {n_drift} drifted features")
    return 0


if __name__ == "__main__":
    sys.exit(main())
