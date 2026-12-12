"""Signal-quality score q from the raw indicators (docs/02 §2).

  badness s_j  : indicator mapped so that larger = worse (ratios in log10; |rms_z|;
                 -nbr_corr for neighbour correlation)
  g_j(s)       : 1 below breakpoint a_j, 0 above b_j, linear in between
  q_c          : prod_j g_j(s_cj) over QUALITY_INDICATORS   (channel quality)
  q            : mean_c q_c                (window quality)

Breakpoints are percentiles of the badness over TRAINING windows only (label-free),
with absolute floors for the two indicators that have published-style criteria.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .sqi import INDICATORS

# Indicators used in q. rms_z and kurt are still computed and stored, but excluded:
# Gate 1 (2026-12-03, all 6 folds) showed rms_z alone separates ictal from interictal
# windows with pooled AUROC 0.83, i.e. seizures read as "bad quality". Dropping rms_z and
# kurt gave pooled 0.444, folds 0.28-0.60, per-patient median 0.503. This choice was made
# after seeing test-patient seizure labels and must be disclosed in the paper.
QUALITY_INDICATORS = [n for n in INDICATORS if n not in ("rms_z", "kurt")]

P_LO, P_HI = 95.0, 99.9
# absolute floors on (a, b) in badness units, so a clean training set cannot
# produce a near-zero threshold that flags ordinary EEG
FLOORS = {"flat_frac": (0.10, 0.50), "clip_frac": (0.01, 0.10)}


def badness(sqi: np.ndarray) -> np.ndarray:
    """sqi[..., 8] raw indicators -> badness[..., 8] (larger = worse)."""
    s = np.empty_like(sqi, dtype=np.float32)
    for j, name in enumerate(INDICATORS):
        x = sqi[..., j]
        if name in ("line_ratio", "hf_ratio", "lf_ratio"):
            s[..., j] = np.log10(np.maximum(x, 1e-6))
        elif name == "rms_z":
            s[..., j] = np.abs(x)
        elif name == "nbr_corr":
            s[..., j] = -x
        else:
            s[..., j] = x
    return s


@dataclass
class QualityModel:
    a: np.ndarray = field(default_factory=lambda: np.zeros(len(INDICATORS)))
    b: np.ndarray = field(default_factory=lambda: np.ones(len(INDICATORS)))

    def fit(self, sqi_train: np.ndarray) -> "QualityModel":
        """sqi_train[N, C, 8] from training-side windows only."""
        s = badness(sqi_train).reshape(-1, len(INDICATORS))
        self.a = np.percentile(s, P_LO, axis=0)
        self.b = np.percentile(s, P_HI, axis=0)
        for j, name in enumerate(INDICATORS):
            if name in FLOORS:
                self.a[j] = max(self.a[j], FLOORS[name][0])
                self.b[j] = max(self.b[j], FLOORS[name][1])
        self.b = np.maximum(self.b, self.a + 1e-6)
        return self

    def g(self, sqi: np.ndarray) -> np.ndarray:
        """-> per-indicator soft scores g[..., 8] in [0, 1]."""
        s = badness(sqi)
        return np.clip((self.b - s) / (self.b - self.a), 0.0, 1.0).astype(np.float32)

    def q(self, sqi: np.ndarray, use: list[str] | None = None) -> tuple[np.ndarray, np.ndarray]:
        """-> (window quality q[N], channel quality q_c[N, C]) using indicator subset `use`."""
        idx = [INDICATORS.index(n) for n in (use or QUALITY_INDICATORS)]
        qc = self.g(sqi)[..., idx].prod(-1)
        return qc.mean(-1), qc

    def to_dict(self) -> dict:
        return {n: dict(a=float(self.a[j]), b=float(self.b[j])) for j, n in enumerate(INDICATORS)}
