"""Federated learning core: local training, diagonal Fisher, server aggregation (docs/02 §3-4).

Methods (docs/03 §4):
  fedavg   B3  sample-count-weighted mean of client models
  fedprox  B4  fedavg + proximal term mu/2 ||theta - theta_global||^2 in local training
  trimmed  B5  coordinate-wise trimmed mean (drop the largest and smallest client values)
  fisher   B6  precision-weighted mean with diagonal empirical Fisher, gamma = 0
  qtla     P   as fisher, but local loss and Fisher weighted per window by q^gamma (gamma > 0)
BatchNorm running statistics are always averaged by sample count (they carry no Fisher).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from ..data.windows import BalancedBatches, WindowSet, to_tensor


@dataclass
class Client:
    cid: int
    patients: list[str]
    ws: WindowSet
    q: np.ndarray            # window quality in [0, 1] (computed locally with the broadcast model)
    n: float                 # true window count (sum of prevalence weights) -> FedAvg weight
    artifact: bool = False   # quality-skew client


def local_update(model: nn.Module, client: Client, device, *, steps: int, lr: float, wd: float,
                 gamma: float = 0.0, mu: float = 0.0, seed: int = 0, augment=None) -> float:
    """`steps` batches (1:4) of local training from the current global weights. Window loss
    weighted by q^gamma (gamma=0 -> unweighted). Fresh Adam each round. Returns mean loss."""
    model.train()
    glob = [p.detach().clone() for p in model.parameters()] if mu > 0 else None
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    qw = client.q.astype(np.float32) ** gamma if gamma > 0 else None
    loss_fn = nn.BCEWithLogitsLoss(reduction="none")
    tot = 0.0
    for idx in BalancedBatches(client.ws.y, n_batches=steps, seed=seed):
        idx = np.sort(idx)
        x = to_tensor(client.ws.x[idx], device)
        if augment is not None:
            x = augment(x)
        y = torch.from_numpy(client.ws.y[idx].astype(np.float32)).to(device)
        loss = loss_fn(model(x), y)
        if qw is not None:
            loss = loss * torch.from_numpy(qw[idx]).to(device)
        loss = loss.mean()
        if glob is not None:
            loss = loss + 0.5 * mu * sum(((p - g) ** 2).sum() for p, g in zip(model.parameters(), glob))
        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite loss on client {client.cid}")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        tot += loss.item()
    return tot / steps


def fisher_diag(model: nn.Module, client: Client, device, *, n_samples: int = 256,
                gamma: float = 0.0, seed: int = 0) -> dict[str, torch.Tensor]:
    """Diagonal empirical Fisher of the client's (quality-tempered) loss:
         Lambda_k = n_k * mean_s  q_s^gamma * g_s^2
    over n_samples windows drawn with the training sampler (1:4); g_s = per-window
    gradient of BCE at the observed label. BatchNorm in eval mode (running stats); the
    module stays in train mode otherwise (cuDNN LSTM backward requires it)."""
    model.train()
    for m in model.modules():
        if isinstance(m, nn.modules.batchnorm._BatchNorm):
            m.eval()
    params = [p for p in model.parameters() if p.requires_grad]
    names = [n for n, p in model.named_parameters() if p.requires_grad]
    F = [torch.zeros_like(p) for p in params]
    idx = next(iter(BalancedBatches(client.ws.y, batch=n_samples, n_batches=1, seed=seed + 10_000)))
    qw = client.q[idx].astype(np.float32) ** gamma if gamma > 0 else np.ones(len(idx), np.float32)
    loss_fn = nn.BCEWithLogitsLoss()
    for i, w in zip(idx, qw):
        x = to_tensor(client.ws.x[i:i + 1], device)
        y = torch.tensor([float(client.ws.y[i])], device=device)
        g = torch.autograd.grad(loss_fn(model(x), y), params)
        for f, gi in zip(F, g):
            f.add_(float(w) * gi.detach() ** 2)
    scale = client.n / len(idx)
    return {n: f * scale for n, f in zip(names, F)}


METHODS = ("fedavg", "fedprox", "trimmed", "fisher", "qtla")


def aggregate(method: str, states: list[dict], ns: list[float], param_keys: set[str],
              fishers: list[dict] | None = None, lam_rel: float = 0.01) -> tuple[dict, dict | None]:
    """Combine client state_dicts. Returns (global state, global precision or None).

    Trainable parameters (param_keys) follow the method. Buffers: BatchNorm running
    statistics -> sample-count-weighted mean; integer counters -> max.
    Precision methods: theta = sum_k (L_k + l0/K) theta_k / (sum_k L_k + l0) per coordinate,
    prior precision l0 = lam_rel * median(sum_k L_k) (scale-free). The summed precision is
    returned for the Laplace posterior."""
    if method not in METHODS:
        raise ValueError(method)
    K = len(states)
    w = np.asarray(ns, np.float64) / np.sum(ns)
    out, prec = {}, None
    if method in ("fisher", "qtla"):
        tot = {k: sum(f[k].double() for f in fishers) for k in param_keys}
        l0 = lam_rel * float(torch.cat([t.flatten() for t in tot.values()]).median()) + 1e-12
        prec = {k: (tot[k] + l0).float() for k in param_keys}
    for k, v0 in states[0].items():
        if not v0.is_floating_point():
            out[k] = max((s[k] for s in states), key=int)
            continue
        stack = torch.stack([s[k].double() for s in states])
        if k not in param_keys or method in ("fedavg", "fedprox"):
            val = sum(float(wi) * v for wi, v in zip(w, stack))
        elif method == "trimmed":
            val = torch.sort(stack, 0).values[1:-1].mean(0) if K > 2 else stack.mean(0)
        else:
            num = sum((f[k].double() + l0 / K) * v for f, v in zip(fishers, stack))
            val = num / (tot[k] + l0)
        out[k] = val.to(v0.dtype)
    return out, prec


def upload_bytes(model: nn.Module, method: str) -> int:
    n = sum(p.numel() for p in model.parameters()) * 4
    return 2 * n if method in ("fisher", "qtla") else n
