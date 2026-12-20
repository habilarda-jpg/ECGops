# Data drift report

Generated 2026-12-20 17:08 UTC by `scripts/drift_report.py`.

## Inputs

- Current: `logs/predictions.jsonl`, 644 predictions from 3 distinct file names, 2026-12-20 17:01:01 to 2026-12-20 17:06:39 UTC. Server latency per ECG: median 202.8 ms, p95 1127.1 ms.
- Reference: TEST_INT, 461 ECGs (input statistics computed here; P(OMI) from `artifacts/omi_package/reference/test_int_ensemble_probs.csv`).
- Test: two-sample Kolmogorov-Smirnov per feature, 49 tests, flagged (**!**) when p < 0.05 / 49 = 1.02e-03 (Bonferroni).

> **Caution:** fewer than 30 predictions or distinct inputs. With so few different ECGs the current distribution is a handful of points, so a flag here says the traffic is not representative of TEST_INT rather than that the population changed.

## Summary

**Drift detected** in 49 of 49 features.

## P(OMI) distribution

| | n | mean | median | p10 | p90 | OMI at W4 | OMI at W8 |
|---|---|---|---|---|---|---|---|
| Reference (TEST_INT) | 461 | 0.166 | 0.121 | 0.029 | 0.375 | 33.6% | 54.0% |
| Current (API log) | 644 | 0.194 | 0.156 | 0.006 | 0.401 | 34.9% | 67.9% |

KS statistic 0.319, p = 9.79e-25: **drift**.

## Input statistics per lead

KS statistic D (p-value) of the per-ECG lead statistics (mV), current vs reference.

| Lead | mean | std | min | max | Drift |
|---|---|---|---|---|---|
| I | 0.53 (7.96e-69) **!** | 0.48 (5.27e-57) **!** | 0.35 (1.30e-29) **!** | 0.48 (1.87e-56) **!** | mean, std, min, max |
| II | 0.48 (6.32e-56) **!** | 0.36 (1.71e-31) **!** | 0.40 (1.19e-39) **!** | 0.44 (2.09e-47) **!** | mean, std, min, max |
| III | 0.47 (2.12e-55) **!** | 0.24 (2.03e-14) **!** | 0.37 (1.19e-32) **!** | 0.54 (1.11e-73) **!** | mean, std, min, max |
| aVR | 0.42 (3.61e-43) **!** | 0.31 (1.17e-23) **!** | 0.33 (1.05e-26) **!** | 0.27 (1.13e-17) **!** | mean, std, min, max |
| aVL | 0.44 (2.03e-46) **!** | 0.68 (1.75e-119) **!** | 0.70 (3.00e-127) **!** | 0.64 (1.26e-102) **!** | mean, std, min, max |
| aVF | 0.48 (5.51e-57) **!** | 0.34 (1.74e-28) **!** | 0.41 (7.46e-42) **!** | 0.38 (1.24e-34) **!** | mean, std, min, max |
| V1 | 0.65 (1.75e-106) **!** | 0.38 (1.24e-34) **!** | 0.44 (2.27e-48) **!** | 0.38 (4.88e-35) **!** | mean, std, min, max |
| V2 | 0.51 (3.71e-64) **!** | 0.33 (4.19e-27) **!** | 0.45 (2.59e-49) **!** | 0.28 (9.14e-19) **!** | mean, std, min, max |
| V3 | 0.21 (6.62e-11) **!** | 0.33 (4.67e-27) **!** | 0.34 (8.17e-28) **!** | 0.46 (2.69e-51) **!** | mean, std, min, max |
| V4 | 0.48 (3.87e-57) **!** | 0.39 (4.65e-37) **!** | 0.35 (1.39e-29) **!** | 0.43 (4.39e-44) **!** | mean, std, min, max |
| V5 | 0.49 (1.06e-59) **!** | 0.32 (5.46e-25) **!** | 0.27 (7.19e-18) **!** | 0.35 (3.25e-29) **!** | mean, std, min, max |
| V6 | 0.30 (1.06e-21) **!** | 0.39 (4.26e-37) **!** | 0.37 (5.21e-33) **!** | 0.31 (2.35e-23) **!** | mean, std, min, max |

## Mean of the lead statistics (mV): reference / current

| Lead | mean | std | min | max |
|---|---|---|---|---|
| I | 0.002 / -0.006 | 0.096 / 0.118 | -0.162 / -0.214 | 0.567 / 0.783 |
| II | 0.008 / 0.012 | 0.102 / 0.094 | -0.220 / -0.144 | 0.516 / 0.562 |
| III | 0.005 / 0.017 | 0.095 / 0.081 | -0.383 / -0.363 | 0.298 / 0.358 |
| aVR | -0.005 / -0.003 | 0.088 / 0.096 | -0.506 / -0.616 | 0.152 / 0.145 |
| aVL | -0.001 / -0.012 | 0.081 / 0.093 | -0.178 / -0.277 | 0.419 / 0.566 |
| aVF | 0.006 / 0.014 | 0.085 / 0.064 | -0.249 / -0.119 | 0.355 / 0.346 |
| V1 | 0.001 / 0.013 | 0.152 / 0.144 | -0.806 / -0.800 | 0.266 / 0.172 |
| V2 | 0.014 / 0.036 | 0.262 / 0.250 | -1.230 / -1.381 | 0.685 / 0.626 |
| V3 | 0.011 / 0.007 | 0.264 / 0.235 | -1.105 / -1.067 | 0.942 / 1.264 |
| V4 | 0.009 / -0.004 | 0.233 / 0.241 | -0.750 / -0.731 | 1.179 / 1.570 |
| V5 | 0.008 / -0.004 | 0.190 / 0.211 | -0.407 / -0.411 | 1.136 / 1.410 |
| V6 | 0.014 / 0.020 | 0.174 / 0.192 | -0.270 / -0.288 | 0.936 / 1.324 |
