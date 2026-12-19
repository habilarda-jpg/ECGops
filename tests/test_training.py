"""ecgops.train: one-epoch runs on synthetic .med files and the package-protection guard."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from omegaconf import DictConfig

from ecgops.model import BaselineCNN
from ecgops.train import check_out_dir, train


@pytest.mark.parametrize("stop", ["auc", "loss"])
def test_train_one_epoch(synthetic_cfg: DictConfig, stop: str) -> None:
    synthetic_cfg.training.stop = stop
    result = train(synthetic_cfg)
    assert result["epochs"] == 1
    assert result["data"]["train"]["n"] == 10  # 15 train.csv rows minus 5 held-out ECGs
    assert {"test_int_W4", "test_int_W8"} <= set(result)
    state = torch.load(result["weights"], weights_only=True)
    BaselineCNN().load_state_dict(state, strict=True)
    assert Path(result["weights"]).with_suffix(".json").exists()


def test_train_limit_and_bad_stop(synthetic_cfg: DictConfig) -> None:
    synthetic_cfg.training.limit = 3
    assert train(synthetic_cfg)["data"]["train"]["n"] == 3
    synthetic_cfg.training.stop = "f1"
    with pytest.raises(ValueError, match="stop"):
        train(synthetic_cfg)


def test_train_refuses_package_dir(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="inside"):
        check_out_dir(tmp_path / "pkg" / "models", tmp_path / "pkg")
    check_out_dir(tmp_path / "models" / "omi", tmp_path / "pkg")  # fine
