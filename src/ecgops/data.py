"""Chongqing ACS dataset: median-beat loading and the train / validation / test splits.

Median beats (``.med``) are int16 little-endian microvolts, ``n_samples`` x ``n_leads`` stored
interleaved. They become float32 millivolts of shape (n_leads, n_samples), clipped to
+-``clip_mv``, exactly as ``artifacts/omi_package/PACKAGE_README.md`` (and
``code_reference/prep.py``) prescribe. The format values come from configs/data/chongqing.yaml;
the defaults below are the package's documented format.

Splits come from ``balanced_set_ECG_list.csv`` (column ``split``: dev_train / dev_val /
test_int). The "full" training set is every train.csv ECG whose patient is in neither dev_val
nor test_int.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

LEADS = ("I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6")
SPLITS = ("dev_train", "dev_val", "test_int")
HELD_OUT_SPLITS = ("dev_val", "test_int")


@dataclass(frozen=True)
class MedFormat:
    """Layout of a .med file and the clipping applied after conversion to mV."""

    n_samples: int = 500
    n_leads: int = 12
    clip_mv: float = 10.0

    @classmethod
    def from_cfg(cls, data_cfg: Mapping[str, Any]) -> MedFormat:
        return cls(int(data_cfg["n_samples"]), int(data_cfg["n_leads"]), float(data_cfg["clip_mv"]))


DEFAULT_FORMAT = MedFormat()


def med_nbytes(fmt: MedFormat = DEFAULT_FORMAT) -> int:
    """Size in bytes of one .med file (int16 per sample and lead)."""
    return fmt.n_samples * fmt.n_leads * 2


def load_median(path: str | Path, fmt: MedFormat = DEFAULT_FORMAT) -> np.ndarray:
    """Read one .med file as float32 mV, shape (n_leads, n_samples), clipped to +-clip_mv."""
    return median_from_array(np.fromfile(path, dtype="<i2"), fmt, source=str(path))


def median_from_bytes(
    data: bytes, fmt: MedFormat = DEFAULT_FORMAT, source: str = "<bytes>"
) -> np.ndarray:
    """Same as :func:`load_median` for the raw bytes of a .med file (e.g. an HTTP upload)."""
    if len(data) % 2:
        raise ValueError(f"{source}: odd byte count {len(data)}, not int16 data")
    return median_from_array(np.frombuffer(data, dtype="<i2"), fmt, source=source)


def median_from_array(raw: np.ndarray, fmt: MedFormat, source: str) -> np.ndarray:
    """int16 microvolts (n_samples * n_leads, interleaved) -> float32 mV (n_leads, n_samples)."""
    expected = fmt.n_samples * fmt.n_leads
    if raw.size != expected:
        raise ValueError(f"{source}: expected {expected} int16 values, got {raw.size}")
    # Same operation order as code_reference/prep.py: cast to float32, then /1000, then clip.
    x = raw.reshape(fmt.n_samples, fmt.n_leads).T.astype(np.float32) / 1000
    return np.ascontiguousarray(np.clip(x, -fmt.clip_mv, fmt.clip_mv), dtype=np.float32)


def load_medians(
    med_dir: str | Path, names: Sequence[str], fmt: MedFormat = DEFAULT_FORMAT
) -> np.ndarray:
    """Load several .med files (names relative to med_dir) into one (N, leads, samples) array."""
    med_dir = Path(med_dir)
    out = np.empty((len(names), fmt.n_leads, fmt.n_samples), dtype=np.float32)
    for i, name in enumerate(names):
        out[i] = load_median(med_dir / name, fmt)
    log.debug("Loaded %d median beats from %s", len(names), med_dir)
    return out


def iter_median_batches(
    med_dir: str | Path, names: Sequence[str], batch_size: int, fmt: MedFormat = DEFAULT_FORMAT
) -> Iterator[np.ndarray]:
    """Yield (<=batch_size, leads, samples) batches in order; only one batch is in memory."""
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")
    names = list(names)
    log.info("Reading %d median beats from %s in batches of %d", len(names), med_dir, batch_size)
    for start in range(0, len(names), batch_size):
        yield load_medians(med_dir, names[start : start + batch_size], fmt)


def read_balanced_list(path: str | Path) -> pd.DataFrame:
    """Read balanced_set_ECG_list.csv and check its split column."""
    meta = pd.read_csv(path)
    unknown = set(meta["split"]) - set(SPLITS)
    if unknown:
        raise ValueError(f"{path}: unknown split values {sorted(unknown)}")
    log.info("Balanced list %s: %s", path, meta["split"].value_counts().reindex(SPLITS).to_dict())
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
    log.info("Full training set: %d of %d train.csv ECGs kept", int(keep.sum()), len(train))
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
    for name, frame in frames.items():
        log.info(
            "Split %s/%s: %d ECGs, %d OMI, %d patients",
            split, name, len(frame), int(frame["OMI"].sum()), frame["Patient_id"].nunique(),
        )  # fmt: skip
    return frames
