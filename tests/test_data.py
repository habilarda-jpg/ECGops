"""ecgops.data: .med loading (shape, dtype, layout, clipping), batching and patient-safe splits."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from ecgops.data import (
    DEFAULT_FORMAT,
    MedFormat,
    iter_median_batches,
    load_median,
    load_medians,
    make_splits,
    patient_overlap,
)
from tests.conftest import make_meta_and_train, random_med, write_med


def test_load_median_shape_dtype_and_layout(tmp_path: Path) -> None:
    raw = np.arange(500 * 12, dtype=np.int16).reshape(500, 12)  # sample-major, 12 leads
    write_med(tmp_path / "a.med", raw)
    x = load_median(tmp_path / "a.med")
    assert x.shape == (12, 500)
    assert x.dtype == np.float32
    assert x.flags["C_CONTIGUOUS"]
    np.testing.assert_allclose(x[3, 7], raw[7, 3] / 1000, rtol=1e-6)  # lead 3, sample 7
    np.testing.assert_allclose(x[:, 0], raw[0] / 1000, rtol=1e-6)


def test_load_median_clips_to_10_mv(tmp_path: Path) -> None:
    raw = np.zeros((500, 12), dtype=np.int16)
    raw[0, 0], raw[1, 5], raw[2, 11] = 32767, -32768, 9999  # +32.8 mV, -32.8 mV, 9.999 mV
    write_med(tmp_path / "c.med", raw)
    x = load_median(tmp_path / "c.med")
    clip = DEFAULT_FORMAT.clip_mv
    assert x[0, 0] == pytest.approx(clip)
    assert x[5, 1] == pytest.approx(-clip)
    assert x[11, 2] == pytest.approx(9.999, rel=1e-6)
    assert np.abs(x).max() <= clip


def test_med_format_from_config(compose_cfg) -> None:
    fmt = MedFormat.from_cfg(compose_cfg(["data.clip_mv=5"]).data)
    assert fmt == MedFormat(n_samples=500, n_leads=12, clip_mv=5.0)


def test_load_median_rejects_wrong_size(tmp_path: Path) -> None:
    np.zeros(100, dtype="<i2").tofile(tmp_path / "bad.med")
    with pytest.raises(ValueError, match="6000"):
        load_median(tmp_path / "bad.med")


def test_batched_loading_matches_single(tmp_path: Path) -> None:
    names = [f"{i:05d}.med" for i in range(7)]
    for i, n in enumerate(names):
        random_med(tmp_path / n, seed=i)
    full = load_medians(tmp_path, names)
    batches = list(iter_median_batches(tmp_path, names, batch_size=3))
    assert [len(b) for b in batches] == [3, 3, 1]
    np.testing.assert_array_equal(np.concatenate(batches), full)
    np.testing.assert_array_equal(full[4], load_median(tmp_path / names[4]))


def test_full_split_excludes_held_out_patients() -> None:
    meta, train = make_meta_and_train()
    frames = make_splits("full", meta, train)
    held = {"P6", "P7", "P8", "P9"}
    assert not held & set(frames["train"]["Patient_id"])
    assert len(frames["train"]) == len(train) - 5  # P6, P8, P9 once and P7 twice
    assert list(frames["val"]["Patient_id"]) == ["P6", "P7"]
    assert list(frames["test"]["Patient_id"]) == ["P8", "P9"]
    assert patient_overlap(frames) == {}


def test_bal_split_and_overlap_detection() -> None:
    meta, _ = make_meta_and_train()
    frames = make_splits("bal", meta)
    assert len(frames["train"]) == 6 and patient_overlap(frames) == {}
    leaky = meta.copy()
    leaky.loc[9, "Patient_id"] = "P0"  # a test_int ECG from a dev_train patient
    with pytest.raises(ValueError, match="patients in two splits"):
        make_splits("bal", leaky)
    with pytest.raises(ValueError):
        make_splits("full", meta)  # needs train.csv
