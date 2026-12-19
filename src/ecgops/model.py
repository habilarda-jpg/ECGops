"""Baseline CNN of Du et al. 2026 (Sci Data), Fig. 9: the architecture of the OMI ensemble.

Copied from artifacts/omi_package/code_reference/model.py. Layer names (c1..c10, pool, act, drop,
fc) are unchanged so the package state_dicts load with ``strict=True``.

Every conv: Conv1d(in, out, kernel=71, stride=1, padding=35) -> ReLU -> Dropout(p).
Three dense-style blocks; inside a block the outputs are concatenated (DenseNet-like),
MaxPool(2) after conv1, conv4 and conv7.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
from torch import nn


def conv(i: int, o: int) -> nn.Conv1d:
    return nn.Conv1d(i, o, kernel_size=71, stride=1, padding=35)


class BaselineCNN(nn.Module):
    def __init__(self, in_len: int = 500, n_classes: int = 2, p_drop: float = 0.3) -> None:
        super().__init__()
        self.c1, self.c2, self.c3 = conv(12, 32), conv(32, 32), conv(64, 32)
        self.c4, self.c5, self.c6 = conv(96, 32), conv(32, 24), conv(56, 24)
        self.c7, self.c8, self.c9 = conv(80, 24), conv(24, 16), conv(40, 16)
        self.c10 = conv(56, 16)
        self.pool, self.act, self.drop = nn.MaxPool1d(2), nn.ReLU(), nn.Dropout(p_drop)
        length = in_len // 2 // 2 // 2
        self.feat_dim = 16 * length
        self.fc = nn.Linear(self.feat_dim, n_classes)

    def block(self, x: torch.Tensor, c: nn.Module) -> torch.Tensor:
        out: torch.Tensor = self.drop(self.act(c(x)))
        return out

    def features(self, x: torch.Tensor) -> torch.Tensor:
        """Deep features (input of fc), shape (N, 16 * in_len // 8)."""
        a1 = self.pool(self.block(x, self.c1))  # 32
        a2 = self.block(a1, self.c2)
        k = torch.cat([a1, a2], 1)  # 64
        a3 = self.block(k, self.c3)
        k = torch.cat([k, a3], 1)  # 96
        b1 = self.pool(self.block(k, self.c4))  # 32
        b2 = self.block(b1, self.c5)
        k = torch.cat([b1, b2], 1)  # 56
        b3 = self.block(k, self.c6)
        k = torch.cat([k, b3], 1)  # 80
        c1 = self.pool(self.block(k, self.c7))  # 24
        c2 = self.block(c1, self.c8)
        k = torch.cat([c1, c2], 1)  # 40
        c3 = self.block(k, self.c9)
        k = torch.cat([k, c3], 1)  # 56
        return self.block(k, self.c10).flatten(1)  # 16 * L

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits: torch.Tensor = self.fc(self.features(x))
        return logits


def build_model(model_cfg: Mapping[str, Any]) -> BaselineCNN:
    """BaselineCNN from configs/model/omi_cnn.yaml (in_len, n_classes, p_drop)."""
    return BaselineCNN(
        in_len=int(model_cfg["in_len"]),
        n_classes=int(model_cfg["n_classes"]),
        p_drop=float(model_cfg["p_drop"]),
    )
