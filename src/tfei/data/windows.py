"""In-memory window sets from the per-patient cache (scripts/build_cache.py) and the
1:4 ictal:interictal batch sampler used by every method (docs/03 §4, matched budget)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch


@dataclass
class WindowSet:
    x: np.ndarray        # float16 [N, 18, 512]
    y: np.ndarray        # int8 [N]
    w: np.ndarray        # float32 [N] true-prevalence weight (interictal = cache stride)
    sqi: np.ndarray      # float32 [N, 18, 8]
    patient: np.ndarray  # object [N]
    file_id: np.ndarray  # int16 [N]
    start_s: np.ndarray  # float32 [N]
    art_frac: np.ndarray | None = None  # artifact caches only: fraction of window corrupted

    def __len__(self):
        return len(self.y)

    def summary(self) -> str:
        return f"{len(self)} windows ({int(self.y.sum())} ictal), {self.x.nbytes / 1e9:.2f} GB"


def load_windows(cache_dir: Path, patients: list[str], verbose: bool = True) -> WindowSet:
    """Windows with any non-finite sample are dropped. Known case: chb17b_69.edf (P17) is
    ~60% flat on all channels, so its median/IQR scaling is ~0 and overflows float16 to
    +-inf (clean cache: 98 windows, none ictal; artifact cache: 110, since injected
    artifacts change that recording's scaling). Clean and artifact sets are never paired
    row by row, so this difference is harmless."""
    parts = []
    for p in patients:
        z = np.load(Path(cache_dir) / f"{p}.npz")
        ok = np.isfinite(z["x"]).all(axis=(1, 2))
        if verbose and not ok.all():
            print(f"  {p}: dropped {int((~ok).sum())} windows with non-finite samples "
                  f"({int(z['y'][~ok].sum())} ictal)")
        d = dict(x=z["x"][ok], y=z["y"][ok], w=z["w"][ok], sqi=z["sqi"][ok],
                 file_id=z["file_id"][ok], start_s=z["start_s"][ok],
                 patient=np.full(int(ok.sum()), p, dtype=object))
        if "art_frac" in z.files:
            d["art_frac"] = z["art_frac"][ok]
        parts.append(d)
    keys = set.intersection(*(set(d) for d in parts))
    return WindowSet(**{k: np.concatenate([d[k] for d in parts]) for k in keys})


def concat_windows(sets: list[WindowSet]) -> WindowSet:
    """Concatenate window sets; art_frac is 0 for sets from a clean cache."""
    sets = [s for s in sets if len(s)]
    af = [s.art_frac if s.art_frac is not None else np.zeros(len(s), np.float32) for s in sets]
    keys = ["x", "y", "w", "sqi", "patient", "file_id", "start_s"]
    return WindowSet(**{k: np.concatenate([getattr(s, k) for s in sets]) for k in keys},
                     art_frac=np.concatenate(af).astype(np.float32))

class BalancedBatches:
    """Batches with a fixed ictal fraction (default 1:4 -> 0.2). Ictal windows are drawn
    with replacement (oversampling); interictal windows without replacement, reshuffled
    when exhausted. Training only; evaluation uses true-prevalence weights instead."""

    def __init__(self, y: np.ndarray, batch: int = 256, pos_frac: float = 0.2,
                 n_batches: int = 400, seed: int = 0):
        self.pos, self.neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
        if len(self.pos) == 0 or len(self.neg) == 0:
            raise ValueError("need both ictal and interictal windows")
        self.n_pos = max(1, round(batch * pos_frac))
        self.n_neg = batch - self.n_pos
        self.n_batches = n_batches
        self.rng = np.random.default_rng(seed)
        self._perm, self._k = self.rng.permutation(self.neg), 0

    def _take_neg(self, n):
        if self._k + n > len(self._perm):
            self._perm, self._k = self.rng.permutation(self.neg), 0
        out = self._perm[self._k:self._k + n]
        self._k += n
        return out

    def __iter__(self):
        for _ in range(self.n_batches):
            idx = np.concatenate([self.rng.choice(self.pos, self.n_pos), self._take_neg(self.n_neg)])
            yield self.rng.permutation(idx)

    def __len__(self):
        return self.n_batches


CLIP = 20.0  # input clamp in robust-scaled units (median/IQR); limits artifact spikes


def to_tensor(x: np.ndarray, device) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(x)).to(device, non_blocking=True).float().clamp_(-CLIP, CLIP)
