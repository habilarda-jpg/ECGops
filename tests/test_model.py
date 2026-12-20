"""ecgops.model: BaselineCNN output shape, size and config-driven construction."""

from __future__ import annotations

import torch

from ecgops.model import BaselineCNN, build_model


def test_baseline_cnn_output_shape_and_params() -> None:
    model = BaselineCNN().eval()
    with torch.no_grad():
        out = model(torch.randn(5, 12, 500))
    assert out.shape == (5, 2)
    assert model.features(torch.randn(2, 12, 500)).shape == (2, 992)
    assert sum(p.numel() for p in model.parameters()) == 888_314  # model_card.json


def test_build_model_from_config(compose_cfg) -> None:
    model = build_model(compose_cfg(["model.p_drop=0.1"]).model)
    assert model.drop.p == 0.1
    assert model.fc.out_features == 2
    # same parameter names as the package weights (strict loading depends on it)
    assert set(model.state_dict()) == set(BaselineCNN().state_dict())
