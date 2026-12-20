"""Shared fixtures. Everything is synthetic or lives in tmp_path: no DVC data, no MLflow.

Tests that need the real Chongqing data and the OMI package are marked ``requires_data`` and
skipped when ``dvc pull`` has not been run.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from hydra import compose, initialize_config_dir
from omegaconf import DictConfig

from ecgops.utils import CONFIG_DIR, PROJECT_ROOT

PACKAGE_DIR = PROJECT_ROOT / "artifacts" / "omi_package"
CHONGQING_DIR = PROJECT_ROOT / "data" / "raw" / "chongqing"
REAL_DATA_AVAILABLE = (CHONGQING_DIR / "med_data").is_dir() and (
    PACKAGE_DIR / "models" / "model_card.json"
).is_file()


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Skip ``requires_data`` tests when the DVC data / package are missing (e.g. in CI)."""
    if REAL_DATA_AVAILABLE:
        return
    skip = pytest.mark.skip(reason="needs data/raw/chongqing and artifacts/omi_package (dvc pull)")
    for item in items:
        if "requires_data" in item.keywords:
            item.add_marker(skip)


def write_med(path: Path, values_uv: np.ndarray) -> None:
    """Write a (500, 12) int16 array (microvolts) in .med layout (interleaved, little-endian)."""
    values_uv.astype("<i2").tofile(path)


def random_med(path: Path, seed: int) -> None:
    rng = np.random.default_rng(seed)
    write_med(path, rng.integers(-3000, 3000, size=(500, 12)))


def make_meta_and_train() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Balanced list (patients P0..P9) and a train.csv that also holds extra patients.

    dev_train P0-P5, dev_val P6-P7, test_int P8-P9. train.csv: P0..P13 plus a second ECG of P7,
    so the full training set keeps 15 - 5 = 10 ECGs.
    """
    meta = pd.DataFrame(
        {
            "ecg_med_record": [f"{i:05d}.med" for i in range(10)],
            "split": ["dev_train"] * 6 + ["dev_val"] * 2 + ["test_int"] * 2,
            "Patient_id": [f"P{i}" for i in range(10)],
            "OMI": [i % 2 for i in range(10)],
        }
    )
    pids = [f"P{i}" for i in range(14)] + ["P7"]
    train = pd.DataFrame(
        {
            "Patient_id": pids,
            "ecg_med_record": [f"{100 + i:05d}.med" for i in range(len(pids))],
            "OMI": [int(i % 3 == 0) for i in range(len(pids))],
        }
    )
    return meta, train


@pytest.fixture
def compose_cfg() -> Callable[..., DictConfig]:
    """Compose the real Hydra config from configs/ with optional CLI-style overrides."""

    def _compose(overrides: list[str] | None = None) -> DictConfig:
        with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base="1.3"):
            return compose(config_name="config", overrides=overrides or [])

    return _compose


@pytest.fixture
def synthetic_cfg(tmp_path: Path, compose_cfg: Callable[..., DictConfig]) -> DictConfig:
    """Tiny synthetic Chongqing layout in tmp_path and a 1-epoch CPU config, tracking off."""
    med_dir = tmp_path / "med"
    med_dir.mkdir()
    meta, train_df = make_meta_and_train()
    for i, name in enumerate([*meta["ecg_med_record"], *train_df["ecg_med_record"]]):
        random_med(med_dir / name, seed=i)
    meta.to_csv(tmp_path / "balanced.csv", index=False)
    train_df.to_csv(tmp_path / "train.csv", index=False)
    return compose_cfg(
        [
            f"package_dir={(tmp_path / 'pkg').as_posix()}",
            f"data.balanced_list={(tmp_path / 'balanced.csv').as_posix()}",
            f"data.med_dir={med_dir.as_posix()}",
            f"data.train_csv={(tmp_path / 'train.csv').as_posix()}",
            f"training.out_dir={(tmp_path / 'out').as_posix()}",
            "training.epochs=1",
            "training.batch_size=4",
            "inference.device=cpu",
            "tracking.mlflow.enabled=false",
            "tracking.wandb.enabled=false",
        ]
    )


class FakeEnsemble:
    """Tiny stand-in for OMIEnsemble (no torch, no package): P(OMI) from the signal spread."""

    member_names = ["fake-member"]

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        if x.ndim != 3 or x.shape[1] != 12:
            raise ValueError(f"expected (N, 12, L), got {x.shape}")
        spread = x.astype(np.float64).std(axis=(1, 2))
        return 1.0 / (1.0 + np.exp(-(spread - 1.0)))


@pytest.fixture
def med_bytes(tmp_path: Path) -> bytes:
    """One synthetic .med file (12,000 bytes), as an upload would send it."""
    path = tmp_path / "synthetic.med"
    random_med(path, seed=7)
    return path.read_bytes()
