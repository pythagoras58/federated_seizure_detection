"""Label-preserving training augmentation for [B, 18, 512] robust-scaled windows (GPU).

  hemisphere swap (p=0.5): exchange left and right chains of the double-banana montage
                           (FP1-F7..P7-O1 <-> FP2-F8..P8-O2, FP1-F3..P3-O1 <-> FP2-F4..P4-O2;
                           FZ-CZ, CZ-PZ unchanged). Seizure lateralisation varies by patient,
                           so a mirrored seizure is still a seizure.
  amplitude scaling      : per-window factor U(0.8, 1.2)
  additive noise         : Gaussian, sigma 0.05 (robust-scaled units)
No time shifts or reversals (they would create edge artifacts / non-physiological signals).
"""
from __future__ import annotations

import torch

from .chbmit import CHANNELS_18

_MIRROR = {"FP1": "FP2", "F7": "F8", "T7": "T8", "P7": "P8", "O1": "O2",
           "F3": "F4", "C3": "C4", "P3": "P4"}
_MIRROR.update({v: k for k, v in list(_MIRROR.items())})


def _swap_index() -> list[int]:
    idx = []
    for ch in CHANNELS_18:
        a, b = ch.split("-")
        idx.append(CHANNELS_18.index(f"{_MIRROR.get(a, a)}-{_MIRROR.get(b, b)}"))
    return idx


SWAP = _swap_index()


def augment(x: torch.Tensor, p_swap=0.5, scale=(0.8, 1.2), noise=0.05) -> torch.Tensor:
    B = x.shape[0]
    flip = torch.rand(B, device=x.device) < p_swap
    x = torch.where(flip[:, None, None], x[:, SWAP], x)
    x = x * torch.empty(B, 1, 1, device=x.device).uniform_(*scale)
    return x + noise * torch.randn_like(x)
