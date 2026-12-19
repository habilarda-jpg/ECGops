"""OMI model: median loading, splits, BaselineCNN, decision rule, ensemble and a training smoke run.

All synthetic (tmp_path) except the strict-load test, which skips when artifacts/omi_package has
not been pulled with DVC.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from hydra import compose, initialize_config_dir
from omegaconf import DictConfig

from ecgops.omi.chongqing import (
    CLIP_MV,
    iter_median_batches,
    load_median,
    load_medians,
    make_splits,
    patient_overlap,
)
from ecgops.omi.ensemble import OMIEnsemble, decide, threshold_for, threshold_metrics
from ecgops.omi.omi_cnn import BaselineCNN
from ecgops.omi.train_omi import check_out_dir, train
from ecgops.utils import CONFIG_DIR, PROJECT_ROOT

PACKAGE_DIR = PROJECT_ROOT / "artifacts" / "omi_package"


def write_med(path: Path, values_uv: np.ndarray) -> None:
    """Write a (500, 12) int16 array (microvolts) in .med layout (interleaved, little-endian)."""
    values_uv.astype("<i2").tofile(path)


def random_med(path: Path, seed: int) -> None:
    rng = np.random.default_rng(seed)
    write_med(path, rng.integers(-3000, 3000, size=(500, 12)))


# --- load_median -------------------------------------------------------------------------------


def test_load_median_shape_dtype_and_layout(tmp_path: Path) -> None:
    raw = np.arange(500 * 12, dtype=np.int16).reshape(500, 12)  # sample-major, 12 leads
    write_med(tmp_path / "a.med", raw)
    x = load_median(tmp_path / "a.med")
    assert x.shape == (12, 500)
    assert x.dtype == np.float32
    assert x.flags["C_CONTIGUOUS"]
    # lead l, sample s = raw[s, l] / 1000 mV
    np.testing.assert_allclose(x[3, 7], raw[7, 3] / 1000, rtol=1e-6)
    np.testing.assert_allclose(x[:, 0], raw[0] / 1000, rtol=1e-6)


def test_load_median_clips_to_10_mv(tmp_path: Path) -> None:
    raw = np.zeros((500, 12), dtype=np.int16)
    raw[0, 0], raw[1, 5], raw[2, 11] = 32767, -32768, 9999  # +32.8 mV, -32.8 mV, 9.999 mV
    write_med(tmp_path / "c.med", raw)
    x = load_median(tmp_path / "c.med")
    assert x[0, 0] == pytest.approx(CLIP_MV)
    assert x[5, 1] == pytest.approx(-CLIP_MV)
    assert x[11, 2] == pytest.approx(9.999, rel=1e-6)
    assert np.abs(x).max() <= CLIP_MV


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


# --- splits ------------------------------------------------------------------------------------


def make_meta_and_train() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Balanced list (patients P0..P9) and a train.csv that also holds extra patients."""
    splits = ["dev_train"] * 6 + ["dev_val"] * 2 + ["test_int"] * 2
    meta = pd.DataFrame(
        {
            "ecg_med_record": [f"{i:05d}.med" for i in range(10)],
            "split": splits,
            "Patient_id": [f"P{i}" for i in range(10)],
            "OMI": [i % 2 for i in range(10)],
        }
    )
    # train.csv: every balanced patient (P7 twice), plus patients P10..P13 outside the balanced set
    pids = [f"P{i}" for i in range(14)] + ["P7"]
    train = pd.DataFrame(
        {
            "Patient_id": pids,
            "ecg_med_record": [f"{100 + i:05d}.med" for i in range(len(pids))],
            "OMI": [i % 3 == 0 for i in range(len(pids))],
        }
    )
    train["OMI"] = train["OMI"].astype(int)
    return meta, train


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


# --- model, decision rule, ensemble ------------------------------------------------------------


def test_baseline_cnn_output_shape_and_params() -> None:
    model = BaselineCNN().eval()
    with torch.no_grad():
        out = model(torch.randn(5, 12, 500))
    assert out.shape == (5, 2)
    assert model.features(torch.randn(2, 12, 500)).shape == (2, 992)
    assert sum(p.numel() for p in model.parameters()) == 888_314  # model_card.json


def test_decide_threshold_rule() -> None:
    assert threshold_for(4) == pytest.approx(0.2)
    assert threshold_for(8) == pytest.approx(1 / 9)
    p = np.array([0.0, 0.1111, 1 / 9, 0.15, 0.1999999, 0.2, 0.9], dtype=np.float32)
    np.testing.assert_array_equal(decide(p, 4), [0, 0, 0, 0, 0, 1, 1])  # p >= 0.2
    np.testing.assert_array_equal(decide(p, 8), [0, 0, 1, 1, 1, 1, 1])  # p >= 1/9
    with pytest.raises(ValueError):
        threshold_for(0)


def test_threshold_metrics_counts() -> None:
    y = np.array([1, 1, 0, 0, 0])
    p = np.array([0.9, 0.1, 0.3, 0.05, 0.0])
    m = threshold_metrics(y, p, 4)  # threshold 0.2 -> pred [1, 0, 1, 0, 0]
    assert (m["tp"], m["fn"], m["fp"], m["tn"], m["called"]) == (1, 1, 1, 2, 2)
    assert m["sens"] == pytest.approx(0.5) and m["spec"] == pytest.approx(2 / 3)
    assert m["f1"] == pytest.approx(0.5)


def test_ensemble_is_mean_of_member_softmax() -> None:
    torch.manual_seed(0)
    members = [BaselineCNN() for _ in range(3)]
    ens = OMIEnsemble(members, torch.device("cpu"), batch_size=2)
    x = np.random.default_rng(0).standard_normal((5, 12, 500)).astype(np.float32)
    with torch.no_grad():
        expected = np.mean(
            [torch.softmax(m.eval()(torch.from_numpy(x)), 1)[:, 1].numpy() for m in members], 0
        )
    members[0].train()  # predict_proba must switch every member back to eval mode
    np.testing.assert_allclose(ens.predict_proba(x), expected, atol=1e-6)
    np.testing.assert_allclose(ens.predict_proba(x), ens.predict_proba(x))  # no dropout


@pytest.mark.skipif(
    not (PACKAGE_DIR / "models" / "model_card.json").exists(),
    reason="artifacts/omi_package not pulled (dvc pull)",
)
def test_package_state_dicts_load_strict() -> None:
    ens = OMIEnsemble.from_package(PACKAGE_DIR, device="cpu")  # load_state_dict(strict=True)
    assert len(ens.models) == 3
    assert ens.predict_proba(np.zeros((2, 12, 500), np.float32)).shape == (2,)


# --- training smoke run ------------------------------------------------------------------------


@pytest.fixture
def omi_train_cfg(tmp_path: Path) -> DictConfig:
    """Tiny synthetic Chongqing layout and a 1-epoch config with tracking off."""
    med_dir = tmp_path / "med"
    med_dir.mkdir()
    meta, train_df = make_meta_and_train()
    for i, name in enumerate([*meta["ecg_med_record"], *train_df["ecg_med_record"]]):
        random_med(med_dir / name, seed=i)
    meta.to_csv(tmp_path / "balanced.csv", index=False)
    train_df.to_csv(tmp_path / "train.csv", index=False)
    with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base="1.3"):
        return compose(
            config_name="omi",
            overrides=[
                f"paths.package_dir={(tmp_path / 'pkg').as_posix()}",
                f"paths.balanced_list={(tmp_path / 'balanced.csv').as_posix()}",
                f"paths.med_dir={med_dir.as_posix()}",
                f"paths.train_csv={(tmp_path / 'train.csv').as_posix()}",
                f"train.out_dir={(tmp_path / 'out').as_posix()}",
                "train.epochs=1",
                "train.batch_size=4",
                "inference.device=cpu",
                "tracking.mlflow.enabled=false",
                "tracking.wandb.enabled=false",
            ],
        )


@pytest.mark.parametrize("stop", ["auc", "loss"])
def test_train_omi_one_epoch(omi_train_cfg: DictConfig, stop: str) -> None:
    omi_train_cfg.train.stop = stop
    result = train(omi_train_cfg)
    assert result["epochs"] == 1
    assert result["data"]["train"]["n"] == 10  # 15 train.csv rows minus 5 held-out ECGs
    state = torch.load(result["weights"], weights_only=True)
    BaselineCNN().load_state_dict(state, strict=True)


def test_train_refuses_package_dir(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="inside"):
        check_out_dir(tmp_path / "pkg" / "models", tmp_path / "pkg")
    check_out_dir(tmp_path / "models" / "omi", tmp_path / "pkg")  # fine
