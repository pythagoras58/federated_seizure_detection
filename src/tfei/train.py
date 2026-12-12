"""Shared training / evaluation steps (used by centralised, local and federated runs)."""
from __future__ import annotations

import random
import time

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from torch import nn

from .data.windows import BalancedBatches, WindowSet, to_tensor


def seed_all(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False


def train_epoch(model: nn.Module, ws: WindowSet, batches: BalancedBatches, opt, device,
                sample_weight: np.ndarray | None = None, augment=None) -> dict:
    """One epoch of BCE training. `sample_weight` (per window, e.g. q^gamma for quality
    tempering) multiplies the per-window loss; None = unweighted."""
    model.train()
    loss_fn = nn.BCEWithLogitsLoss(reduction="none")
    t0, tot, n = time.time(), 0.0, 0
    for idx in batches:
        idx = np.sort(idx)  # monotone indices: faster numpy gather
        x = to_tensor(ws.x[idx], device)
        if augment is not None:
            x = augment(x)
        y = torch.from_numpy(ws.y[idx].astype(np.float32)).to(device)
        # float32 throughout: fp16 autocast produced NaN (activation overflow) in smoke tests
        loss = loss_fn(model(x), y)
        if sample_weight is not None:
            loss = loss * torch.from_numpy(sample_weight[idx]).to(device)
        loss = loss.mean()
        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite training loss after {n} batches")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        tot += loss.item()
        n += 1
    return dict(loss=tot / max(n, 1), sec=time.time() - t0)


@torch.no_grad()
def predict(model: nn.Module, ws: WindowSet, device, batch: int = 1024) -> np.ndarray:
    model.eval()
    out = np.empty(len(ws), np.float32)
    for s in range(0, len(ws), batch):
        x = to_tensor(ws.x[s:s + batch], device)
        out[s:s + batch] = torch.sigmoid(model(x)).cpu().numpy()
    if not np.isfinite(out).all():
        raise FloatingPointError("non-finite predictions")
    return out


def window_metrics(y: np.ndarray, p: np.ndarray, w: np.ndarray) -> dict:
    """AUPRC / AUROC at true prevalence: interictal windows carry weight = cache stride."""
    return dict(auprc=float(average_precision_score(y, p, sample_weight=w)),
                auroc=float(roc_auc_score(y, p, sample_weight=w)))
