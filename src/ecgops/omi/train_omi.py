"""Train one BaselineCNN member of the OMI ensemble (``uv run train-omi``).

Port of artifacts/omi_package/code_reference/exp.py for arch=baseline, input=med, head=2,
nstemi=1: Adam (lr 1e-4, weight decay 0.01), batch 32, CosineAnnealingLR(T_max 20), weighted
cross-entropy [1, wfn], early stopping on validation loss or AUC with ``patience``. The final
ensemble members were trained with split=full wfn=1 stop=auc, seeds 42 / 1 / 2.

Example: ``uv run train-omi train.seed=1`` (writes models/omi/omi-full-s1.pt). For a smoke
test: ``uv run train-omi train.epochs=1 train.limit=64 train.out_dir=<tmp>``.
"""

from __future__ import annotations

import copy
import json
import time
from pathlib import Path
from typing import Any

import hydra
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from loguru import logger
from omegaconf import DictConfig

from ecgops.omi.chongqing import load_medians, make_splits, read_balanced_list
from ecgops.omi.ensemble import safe_auc, select_device, threshold_metrics
from ecgops.omi.omi_cnn import BaselineCNN
from ecgops.tracking import ExperimentTracker
from ecgops.utils import CONFIG_DIR, abs_path, setup_logging


def set_seed(seed: int) -> None:
    """Same seeding as code_reference/common.py (NumPy + torch), so CPU runs reproduce it."""
    np.random.seed(seed)
    torch.manual_seed(seed)


@torch.no_grad()
def p_omi(model: BaselineCNN, x: torch.Tensor, device: torch.device, bs: int = 128) -> np.ndarray:
    """P(OMI) = softmax[:, 1] in eval mode."""
    model.eval()
    parts = [
        F.softmax(model(x[i : i + bs].to(device)), 1)[:, 1].cpu().numpy()
        for i in range(0, len(x), bs)
    ]
    return np.concatenate(parts)


def check_out_dir(out_dir: Path, package_dir: Path) -> None:
    """Refuse to write into the package: its weights are the released model."""
    out, pkg = out_dir.resolve(), package_dir.resolve()
    if out == pkg or pkg in out.parents:
        raise ValueError(f"train.out_dir {out_dir} is inside {package_dir}; choose another folder")


def load_frames(cfg: DictConfig) -> dict[str, pd.DataFrame]:
    meta = read_balanced_list(abs_path(cfg.paths.balanced_list))
    train_csv = pd.read_csv(abs_path(cfg.paths.train_csv)) if cfg.train.split == "full" else None
    frames = make_splits(cfg.train.split, meta, train_csv)
    if cfg.train.limit:
        frames = {k: v.head(int(cfg.train.limit)).reset_index(drop=True) for k, v in frames.items()}
    return frames


def train(cfg: DictConfig) -> dict[str, Any]:
    """Train, save the best state_dict and return the result summary."""
    t = cfg.train
    if t.stop not in ("loss", "auc"):
        raise ValueError(f"train.stop must be 'loss' or 'auc', got {t.stop!r}")
    out_dir = abs_path(t.out_dir)
    check_out_dir(out_dir, abs_path(cfg.paths.package_dir))
    torch.set_num_threads(int(t.torch_threads))
    torch.set_flush_denormal(True)  # avoids slow denormal arithmetic in long runs (as exp.py)
    device = select_device(cfg.inference.device)

    frames = load_frames(cfg)
    med_dir = abs_path(cfg.paths.med_dir)
    x = {
        k: torch.from_numpy(load_medians(med_dir, f["ecg_med_record"].tolist()))
        for k, f in frames.items()
    }
    y = {k: torch.from_numpy(f["OMI"].to_numpy().astype(np.int64)) for k, f in frames.items()}
    info = {k: {"n": len(f), "omi": int(f["OMI"].sum())} for k, f in frames.items()}
    logger.info("Split {}: {}", t.split, info)

    set_seed(int(t.seed))
    model = BaselineCNN(in_len=x["train"].shape[2], p_drop=float(t.p_drop)).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=float(t.lr), weight_decay=float(t.weight_decay))
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=int(t.t_max))
    cw = torch.tensor([1.0, float(t.wfn)], device=device)
    g = torch.Generator().manual_seed(int(t.seed))
    xv, yv = x["val"], y["val"]
    yv_np = yv.numpy()

    best, best_state, best_epoch, wait, epochs_run = np.inf, None, -1, 0, 0
    t00 = time.time()
    with ExperimentTracker(cfg, run_name=str(t.name), run_type="training") as tracker:
        for ep in range(int(t.epochs)):
            model.train()
            perm = torch.randperm(len(x["train"]), generator=g)
            tl, t0 = 0.0, time.time()
            for i in range(0, len(perm), int(t.batch_size)):
                idx = perm[i : i + int(t.batch_size)]
                opt.zero_grad()
                logits = model(x["train"][idx].to(device))
                loss = F.cross_entropy(logits, y["train"][idx].to(device), weight=cw)
                loss.backward()
                opt.step()
                tl += loss.item() * len(idx)
            sch.step()
            model.eval()
            with torch.no_grad():
                vl = sum(
                    F.cross_entropy(
                        model(xv[i : i + 256].to(device)),
                        yv[i : i + 256].to(device),
                        weight=cw,
                        reduction="sum",
                    ).item()
                    for i in range(0, len(xv), 256)
                ) / len(xv)
            val_auc = safe_auc(yv_np, p_omi(model, xv, device))
            crit = vl if t.stop == "loss" else -val_auc
            epochs_run = ep + 1
            train_loss = tl / len(perm)
            logger.info(
                "ep {:2d} train {:.4f} val {:.4f} val_auc {:.4f} crit {:.4f} ({:.0f}s)",
                ep, train_loss, vl, val_auc, crit, time.time() - t0,
            )  # fmt: skip
            tracker.log_metrics(
                {"train_loss": train_loss, "val_loss": vl, "val_auc": val_auc}, step=ep
            )
            if crit < best - 1e-4:
                best, best_state, best_epoch, wait = crit, copy.deepcopy(model.state_dict()), ep, 0
            else:
                wait += 1
                if wait >= int(t.patience):
                    break

        if best_state is None:  # e.g. NaN criterion (single-class val set in a smoke test)
            logger.warning("No epoch improved the criterion; keeping the last weights.")
        else:
            model.load_state_dict(best_state)
        out_dir.mkdir(parents=True, exist_ok=True)
        weights_path = out_dir / f"{t.name}.pt"
        torch.save(model.state_dict(), weights_path)

        pv, pt = p_omi(model, xv, device), p_omi(model, x["test"], device)
        yt_np = y["test"].numpy()
        result: dict[str, Any] = {
            "name": str(t.name),
            "split": str(t.split),
            "wfn": float(t.wfn),
            "seed": int(t.seed),
            "stop": str(t.stop),
            "patience": int(t.patience),
            "data": info,
            "epochs": epochs_run,
            "best_epoch": best_epoch,
            "minutes": round((time.time() - t00) / 60, 2),
            "val_auc": safe_auc(yv_np, pv),
            "test_int_auc": safe_auc(yt_np, pt),
            "test_int_W4": threshold_metrics(yt_np, pt, 4),
            "weights": str(weights_path),
        }
        result_path = out_dir / f"{t.name}.json"
        result_path.write_text(json.dumps(result, indent=2, default=float))
        tracker.log_metrics(
            {"best_val_auc": result["val_auc"], "test_int_auc": result["test_int_auc"]}
        )
        tracker.log_artifact(result_path)
    logger.info("Saved {} (val AUC {:.4f}, TEST_INT AUC {:.4f})",
                weights_path, result["val_auc"], result["test_int_auc"])  # fmt: skip
    return result


@hydra.main(config_path=str(CONFIG_DIR), config_name="omi", version_base="1.3")
def main(cfg: DictConfig) -> None:
    """Entry point for the ``train-omi`` console script."""
    setup_logging()
    train(cfg)


if __name__ == "__main__":
    main()
