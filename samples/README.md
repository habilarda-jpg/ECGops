# Example ECGs

Three TEST_INT median beats from the Chongqing ACS dataset (`data/raw/chongqing/med_data`),
copied for the web page and the load test (`locustfile.py`). Each is 12,000 bytes: int16
little-endian microvolts, 500 samples x 12 leads, interleaved. `samples.json` lists them.

| File | Record | Ground truth | Reference P(OMI) | W4 (0.200) | W8 (0.111) |
|---|---|---|---|---|---|
| omi_stemi_14345.med | 14345.med | OMI, STEMI | 0.4011 | OMI | OMI |
| omi_nstemi_01147.med | 01147.med | OMI, NSTEMI | 0.1565 | no OMI | OMI |
| no_omi_07080.med | 07080.med | no OMI, no AMI | 0.0063 | no OMI | no OMI |

Reference P(OMI) is `artifacts/omi_package/reference/test_int_ensemble_probs.csv`.
