"""ecgops.ensemble: the 1/(1+W) decision rule, threshold metrics and ensemble averaging."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from ecgops.ensemble import OMIEnsemble, decide, threshold_for, threshold_metrics
from ecgops.model import BaselineCNN
from tests.conftest import PACKAGE_DIR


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
    with pytest.raises(ValueError):
        ens.predict_proba(x[:, :6])


@pytest.mark.requires_data
def test_package_state_dicts_load_strict(compose_cfg) -> None:
    cfg = compose_cfg()
    ens = OMIEnsemble.from_package(PACKAGE_DIR, cfg.model, batch_size=64, device="cpu")
    assert len(ens.models) == 3  # each loaded with load_state_dict(strict=True)
    assert ens.predict_proba(np.zeros((2, 12, 500), np.float32)).shape == (2,)
