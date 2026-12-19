"""Chongqing ACS dataset: median-beat loading and the train / validation / test splits.

Median beats (``.med``) are int16 little-endian microvolts, 500 samples x 12 leads stored
interleaved. They become float32 millivolts of shape (12, 500), clipped to +-10 mV, exactly as
``artifacts/omi_package/PACKAGE_README.md`` (and ``code_reference/prep.py``) prescribe.

Splits come from ``artifacts/omi_package/data/balanced_set_ECG_list.csv`` (column ``split``:
dev_train / dev_val / test_int). The "full" training set is every train.csv ECG whose patient is
in neither dev_val nor test_int.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

N_SAMPLES = 500
N_LEADS = 12
CLIP_MV = 10.0
LEADS = ("I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6")
SPLITS = ("dev_train", "dev_val", "test_int")
HELD_OUT_SPLITS = ("dev_val", "test_int")


def load_median(path: str | Path) -> np.ndarray:
    """Read one .med file as float32 mV, shape (12, 500), clipped to +-10 mV."""
    raw = np.fromfile(path, dtype="<i2")
    if raw.size != N_SAMPLES * N_LEADS:
        raise ValueError(f"{path}: expected {N_SAMPLES * N_LEADS} int16 values, got {raw.size}")
    # Same operation order as code_reference/prep.py: cast to float32, then /1000, then clip.
    x = raw.reshape(N_SAMPLES, N_LEADS).T.astype(np.float32) / 1000
    return np.ascontiguousarray(np.clip(x, -CLIP_MV, CLIP_MV), dtype=np.float32)


def load_medians(med_dir: str | Path, names: Sequence[str]) -> np.ndarray:
    """Load several .med files (names relative to med_dir) into one (N, 12, 500) float32 array."""
    med_dir = Path(med_dir)
    out = np.empty((len(names), N_LEADS, N_SAMPLES), dtype=np.float32)
    for i, name in enumerate(names):
        out[i] = load_median(med_dir / name)
    return out


def iter_median_batches(
    med_dir: str | Path, names: Sequence[str], batch_size: int = 64
) -> Iterator[np.ndarray]:
    """Yield (<=batch_size, 12, 500) float32 batches in order, so only one batch is in memory."""
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")
    names = list(names)
    for start in range(0, len(names), batch_size):
        yield load_medians(med_dir, names[start : start + batch_size])


def read_balanced_list(path: str | Path) -> pd.DataFrame:
    """Read balanced_set_ECG_list.csv and check its split column."""
    meta = pd.read_csv(path)
    unknown = set(meta["split"]) - set(SPLITS)
    if unknown:
        raise ValueError(f"{path}: unknown split values {sorted(unknown)}")
    return meta


def split_frame(meta: pd.DataFrame, split: str) -> pd.DataFrame:
    """Rows of the balanced list in one split (original order, index reset)."""
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
    return meta[meta["split"] == split].reset_index(drop=True)


def held_out_patients(meta: pd.DataFrame) -> set[str]:
    """Patients of the balanced dev_val and test_int splits (never used for full training)."""
    return set(meta.loc[meta["split"].isin(HELD_OUT_SPLITS), "Patient_id"])


def full_train_frame(train: pd.DataFrame, meta: pd.DataFrame) -> pd.DataFrame:
    """All train.csv rows whose Patient_id is not in dev_val or test_int (train.csv order)."""
    keep = ~train["Patient_id"].isin(held_out_patients(meta))
    return train[keep].reset_index(drop=True)


def patient_overlap(frames: Mapping[str, pd.DataFrame]) -> dict[str, set[str]]:
    """Patients shared by any two of the given splits ({"a|b": {...}}; empty when disjoint)."""
    names = list(frames)
    patients = {n: set(frames[n]["Patient_id"]) for n in names}
    overlap = {}
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            if shared := patients[a] & patients[b]:
                overlap[f"{a}|{b}"] = shared
    return overlap


def make_splits(
    split: str, meta: pd.DataFrame, train: pd.DataFrame | None = None
) -> dict[str, pd.DataFrame]:
    """Train / val / test frames for ``split`` = "bal" (balanced dev_train) or "full".

    val and test are always the balanced dev_val and test_int. Raises if a patient appears in
    two splits.
    """
    if split == "bal":
        train_df = split_frame(meta, "dev_train")
    elif split == "full":
        if train is None:
            raise ValueError("split='full' needs the train.csv frame")
        train_df = full_train_frame(train, meta)
    else:
        raise ValueError(f"split must be 'bal' or 'full', got {split!r}")
    frames = {
        "train": train_df,
        "val": split_frame(meta, "dev_val"),
        "test": split_frame(meta, "test_int"),
    }
    if overlap := patient_overlap(frames):
        raise ValueError(f"patients in two splits: { {k: len(v) for k, v in overlap.items()} }")
    return frames
