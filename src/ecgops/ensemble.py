"""The final OMI model: mean P(OMI) of the BaselineCNN members listed in model_card.json.

Recipe (PACKAGE_README.md): each member in eval mode, softmax(logits)[:, 1] = P(OMI), ensemble =
mean of the members. Decision with cost weight W (a missed OMI costs W false alarms): OMI if
p >= 1 / (1 + W); W4 (threshold 0.2) is the default, W8 (0.111) the high-sensitivity setting.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

from ecgops.data import DEFAULT_FORMAT, MedFormat, iter_median_batches
from ecgops.model import BaselineCNN, build_model
from ecgops.utils import select_device

log = logging.getLogger(__name__)


def threshold_for(w: float) -> float:
    """Cost-weighted decision threshold 1 / (1 + W)."""
    if w <= 0:
        raise ValueError("W must be > 0")
    return 1.0 / (1.0 + w)


def decide(p: np.ndarray | Sequence[float], w: float) -> np.ndarray:
    """0/1 OMI decisions: 1 where p >= 1 / (1 + W) (compared in float64)."""
    return (np.asarray(p, dtype=np.float64) >= threshold_for(w)).astype(np.int64)


def threshold_metrics(y: np.ndarray, p: np.ndarray, w: float) -> dict[str, float]:
    """Confusion counts and sens / spec / PPV / NPV / accuracy / F1 at threshold 1 / (1 + W)."""
    y = np.asarray(y).astype(np.int64)
    pred = decide(p, w)
    tp = int(((pred == 1) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())

    def ratio(a: float, b: float) -> float:
        return a / b if b else float("nan")

    return {
        "threshold": threshold_for(w),
        "called": int(pred.sum()),
        "sens": ratio(tp, tp + fn),
        "spec": ratio(tn, tn + fp),
        "ppv": ratio(tp, tp + fp),
        "npv": ratio(tn, tn + fn),
        "acc": ratio(tp + tn, len(y)),
        "f1": ratio(2 * tp, 2 * tp + fp + fn),
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
    }


def safe_auc(y: np.ndarray, p: np.ndarray) -> float:
    """ROC AUC, or NaN when y holds only one class."""
    return float(roc_auc_score(y, p)) if len(np.unique(y)) > 1 else float("nan")


def load_model_card(package_dir: str | Path) -> dict[str, Any]:
    card: dict[str, Any] = json.loads(
        (Path(package_dir) / "models" / "model_card.json").read_text()
    )
    return card


class OMIEnsemble:
    """Load the package members (strict state_dict load) and average their P(OMI)."""

    def __init__(
        self,
        models: Sequence[BaselineCNN],
        device: torch.device,
        batch_size: int,
        member_names: Sequence[str] = (),
        fmt: MedFormat = DEFAULT_FORMAT,
    ) -> None:
        if not models:
            raise ValueError("the ensemble needs at least one model")
        self.models = [m.to(device).eval() for m in models]
        self.device = device
        self.batch_size = batch_size
        self.member_names = list(member_names)
        self.fmt = fmt

    @classmethod
    def from_package(
        cls,
        package_dir: str | Path,
        model_cfg: Mapping[str, Any],
        batch_size: int,
        device: str | torch.device = "auto",
        fmt: MedFormat = DEFAULT_FORMAT,
    ) -> OMIEnsemble:
        """Build the ensemble from <package_dir>/models/model_card.json and its member .pt files."""
        models_dir = Path(package_dir) / "models"
        card = load_model_card(package_dir)
        dev = device if isinstance(device, torch.device) else select_device(device)
        models = []
        for member in card["members"]:
            state = torch.load(models_dir / member, map_location="cpu", weights_only=True)
            model = build_model(model_cfg)
            model.load_state_dict(state, strict=True)  # raises on any missing/unexpected key
            log.info("Loaded member %s (strict state_dict)", member)
            models.append(model)
        log.info("OMI ensemble of %d members on %s, batch size %d", len(models), dev, batch_size)
        return cls(models, dev, batch_size, member_names=card["members"], fmt=fmt)

    @torch.no_grad()
    def _batch_proba(self, x: np.ndarray) -> np.ndarray:
        xt = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)).to(self.device)
        member_p = [F.softmax(m(xt), dim=1)[:, 1].cpu().numpy() for m in self.models]
        return np.mean(member_p, axis=0)

    def predict_proba_batches(self, batches: Iterable[np.ndarray]) -> np.ndarray:
        """P(OMI) for an iterable of (n, leads, samples) batches, concatenated in order."""
        for m in self.models:
            m.eval()
        parts = [self._batch_proba(b) for b in batches]
        return np.concatenate(parts) if parts else np.empty(0, dtype=np.float32)

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        """P(OMI) for an (N, leads, samples) float32 array, in chunks of ``batch_size``."""
        if x.ndim != 3 or x.shape[1] != self.fmt.n_leads:
            raise ValueError(f"expected (N, {self.fmt.n_leads}, L), got {x.shape}")
        bs = self.batch_size
        return self.predict_proba_batches(x[i : i + bs] for i in range(0, len(x), bs))

    def predict_med_files(self, med_dir: str | Path, names: Sequence[str]) -> np.ndarray:
        """P(OMI) for .med files, read from disk batch by batch (low memory)."""
        batches = iter_median_batches(med_dir, names, self.batch_size, self.fmt)
        return self.predict_proba_batches(batches)
