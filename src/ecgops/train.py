"""Train one BaselineCNN member of the OMI ensemble (``uv run train``).

Port of artifacts/omi_package/code_reference/exp.py for arch=baseline, input=med, head=2,
nstemi=1: Adam with weight decay, CosineAnnealingLR, weighted cross-entropy [1, wfn], early
stopping on validation loss or AUC. Every hyperparameter is in configs/training/default.yaml;
the final ensemble members were trained with split=full wfn=1 stop=auc, seeds 42 / 1 / 2.

Example: ``uv run train seed=1`` (writes models/omi/omi-full-s1.pt). Smoke test:
``uv run train training.epochs=1 training.limit=64 training.out_dir=<tmp>``.
"""

from __future__ import annotations

import copy
import json
import logging
import time
from pathlib import Path
from typing import Any

import hydra
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from omegaconf import DictConfig

from ecgops.data import MedFormat, load_medians, make_splits, read_balanced_list
from ecgops.ensemble import safe_auc, threshold_metrics
from ecgops.model import BaselineCNN, build_model
from ecgops.tracking import ExperimentTracker
from ecgops.utils import CONFIG_DIR, abs_path, seed_everything, select_device, setup_logging

log = logging.getLogger(__name__)


@torch.no_grad()
def p_omi(model: BaselineCNN, x: torch.Tensor, device: torch.device, bs: int) -> np.ndarray:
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
        raise ValueError(f"training.out_dir {out_dir} is inside {package_dir}; choose another")


def load_frames(cfg: DictConfig) -> dict[str, pd.DataFrame]:
    """Train / val / test frames of ``training.split``, cut to ``training.limit`` rows if set."""
    t = cfg.training
    meta = read_balanced_list(abs_path(cfg.data.balanced_list))
    train_csv = pd.read_csv(abs_path(cfg.data.train_csv)) if t.split == "full" else None
    frames = make_splits(t.split, meta, train_csv)
    if t.limit:
        log.warning("training.limit=%d: using only the first rows of each split", t.limit)
        frames = {k: v.head(int(t.limit)).reset_index(drop=True) for k, v in frames.items()}
    return frames


def train(cfg: DictConfig) -> dict[str, Any]:
    """Train, save the best state_dict and return the result summary."""
    t = cfg.training
    if t.stop not in ("loss", "auc"):
        raise ValueError(f"training.stop must be 'loss' or 'auc', got {t.stop!r}")
    out_dir = abs_path(t.out_dir)
    check_out_dir(out_dir, abs_path(cfg.package_dir))
    torch.set_num_threads(int(t.torch_threads))
    torch.set_flush_denormal(True)  # avoids slow denormal arithmetic in long runs (as exp.py)
    device = select_device(cfg.inference.device)
    bs, eval_bs = int(t.batch_size), int(t.eval_batch_size)

    frames = load_frames(cfg)
    med_dir, fmt = abs_path(cfg.data.med_dir), MedFormat.from_cfg(cfg.data)
    log.info("Loading median beats for %s", {k: len(f) for k, f in frames.items()})
    x = {
        k: torch.from_numpy(load_medians(med_dir, f["ecg_med_record"].tolist(), fmt))
        for k, f in frames.items()
    }
    y = {k: torch.from_numpy(f["OMI"].to_numpy().astype(np.int64)) for k, f in frames.items()}
    info = {k: {"n": len(f), "omi": int(f["OMI"].sum())} for k, f in frames.items()}

    seed_everything(int(t.seed))
    model = build_model(cfg.model).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=float(t.lr), weight_decay=float(t.weight_decay))
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=int(t.t_max))
    cw = torch.tensor([1.0, float(t.wfn)], device=device)
    g = torch.Generator().manual_seed(int(t.seed))
    xv, yv = x["val"], y["val"]
    yv_np = yv.numpy()
    log.info(
        "Training %s: split=%s wfn=%s seed=%s stop=%s patience=%s, up to %s epochs on %s",
        t.name, t.split, t.wfn, t.seed, t.stop, t.patience, t.epochs, device,
    )  # fmt: skip

    best, best_state, best_epoch, wait, epochs_run = np.inf, None, -1, 0, 0
    t00 = time.time()
    with ExperimentTracker(cfg, run_name=str(t.name), run_type="training") as tracker:
        for ep in range(int(t.epochs)):
            model.train()
            perm = torch.randperm(len(x["train"]), generator=g)
            tl, t0 = 0.0, time.time()
            for i in range(0, len(perm), bs):
                idx = perm[i : i + bs]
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
                        model(xv[i : i + eval_bs].to(device)),
                        yv[i : i + eval_bs].to(device),
                        weight=cw,
                        reduction="sum",
                    ).item()
                    for i in range(0, len(xv), eval_bs)
                ) / len(xv)
            val_auc = safe_auc(yv_np, p_omi(model, xv, device, eval_bs))
            crit = vl if t.stop == "loss" else -val_auc
            epochs_run = ep + 1
            train_loss = tl / len(perm)
            log.info(
                "ep %2d train %.4f val %.4f val_auc %.4f crit %.4f (%.0fs)",
                ep, train_loss, vl, val_auc, crit, time.time() - t0,
            )  # fmt: skip
            tracker.log_metrics(
                {"train_loss": train_loss, "val_loss": vl, "val_auc": val_auc}, step=ep
            )
            if crit < best - float(t.min_delta):
                best, best_state, best_epoch, wait = crit, copy.deepcopy(model.state_dict()), ep, 0
            else:
                wait += 1
                if wait >= int(t.patience):
                    log.info("Early stopping after %d epochs without improvement", wait)
                    break

        if best_state is None:  # e.g. NaN criterion (single-class val set in a smoke test)
            log.warning("No epoch improved the criterion; keeping the last weights.")
        else:
            model.load_state_dict(best_state)
        out_dir.mkdir(parents=True, exist_ok=True)
        weights_path = out_dir / f"{t.name}.pt"
        torch.save(model.state_dict(), weights_path)

        pv, pt = p_omi(model, xv, device, eval_bs), p_omi(model, x["test"], device, eval_bs)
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
            **{
                f"test_int_W{w}": threshold_metrics(yt_np, pt, float(w))
                for w in cfg.evaluation.weights
            },
            "weights": str(weights_path),
        }
        result_path = out_dir / f"{t.name}.json"
        result_path.write_text(json.dumps(result, indent=2, default=float))
        tracker.log_metrics(
            {"best_val_auc": result["val_auc"], "test_int_auc": result["test_int_auc"]}
        )
        tracker.log_artifact(result_path)
    log.info(
        "Saved %s (best epoch %d, val AUC %.4f, TEST_INT AUC %.4f)",
        weights_path, best_epoch, result["val_auc"], result["test_int_auc"],
    )  # fmt: skip
    return result


@hydra.main(config_path=str(CONFIG_DIR), config_name="config", version_base="1.3")
def main(cfg: DictConfig) -> None:
    """Entry point for the ``train`` console script."""
    setup_logging()
    train(cfg)


if __name__ == "__main__":
    main()
