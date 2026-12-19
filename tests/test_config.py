"""The Hydra configs in configs/: composition, interpolation and CLI-style overrides."""

from __future__ import annotations

import pytest
from hydra.errors import ConfigCompositionException


def test_config_composes_with_defaults(compose_cfg) -> None:
    cfg = compose_cfg()
    assert cfg.training.seed == cfg.seed == 42
    assert cfg.training.name == "omi-full-s42"
    assert cfg.model.in_len == cfg.data.n_samples == 500
    assert cfg.data.balanced_list.startswith(cfg.package_dir)
    assert list(cfg.evaluation.weights) == [4, 8]
    assert cfg.inference.batch_size == 64


def test_overrides_propagate(compose_cfg) -> None:
    cfg = compose_cfg(["seed=1", "training.split=bal", "training.lr=5e-4"])
    assert cfg.training.seed == 1 and cfg.training.name == "omi-bal-s1"
    assert cfg.training.lr == 5e-4


def test_unknown_key_is_rejected(compose_cfg) -> None:
    with pytest.raises(ConfigCompositionException):
        compose_cfg(["training.not_a_key=1"])
