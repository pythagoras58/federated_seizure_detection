"""Raw per-channel, per-window signal-quality indicators (Component A, docs/02 §2).

Only the raw indicators are computed here. The soft-threshold maps g_j and
the quality score q are fitted later on TRAINING clients only, so that no
test-patient statistics leak into the quality model.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import kurtosis

from .chbmit import CHAINS

INDICATORS = [
    "flat_frac",     # fraction of zero first differences (disconnected / flat electrode)
    "clip_frac",     # fraction of samples within 1% of the physical range limits (saturation)
    "line_ratio",    # P[58,62] / P[1,45]   (60 Hz mains; measured BEFORE notch filtering)
    "hf_ratio",      # P[45,100] excl. 58-62 / P[1,45]   (EMG)
    "lf_ratio",      # P[0.1,1] / P[1,45]   (drift / movement)
    "rms_z",         # robust z of log-RMS vs. the recording's own channel median/MAD
    "kurt",          # excess kurtosis (pops, transients)
    "nbr_corr",      # median |corr| with chain neighbours (isolated bad channel)
]


def _band(freqs, lo, hi):
    return (freqs >= lo) & (freqs < hi)


def window_view(x: np.ndarray, win: int, hop: int) -> np.ndarray:
    """x[C, T] -> strided view [N, C, win] (no copy)."""
    n = (x.shape[1] - win) // hop + 1
    v = np.lib.stride_tricks.sliding_window_view(x, win, axis=1)[:, ::hop][:, :n]
    return v.transpose(1, 0, 2)


def compute_indicators(raw: np.ndarray, fs: float, pmin: np.ndarray, pmax: np.ndarray,
                       win_s: float = 4.0, hop_s: float = 1.0, chunk: int = 512) -> np.ndarray:
    """raw[C, T] in microvolts (unfiltered) -> indicators[N, C, len(INDICATORS)] float32."""
    win, hop = int(round(win_s * fs)), int(round(hop_s * fs))
    W = window_view(raw, win, hop)
    N, C, _ = W.shape
    out = np.empty((N, C, len(INDICATORS)), np.float32)

    freqs = np.fft.rfftfreq(win, 1 / fs)
    ref = _band(freqs, 1, 45) & ~_band(freqs, 58, 62)
    line = _band(freqs, 58, 62)
    hf = _band(freqs, 45, 100) & ~line
    lf = _band(freqs, 0.1, 1)
    hann = np.hanning(win).astype(np.float32)
    rng = (pmax - pmin)[None, :, None]
    lo_lim, hi_lim = (pmin[None, :, None] + 0.01 * rng), (pmax[None, :, None] - 0.01 * rng)
    eps = 1e-12

    log_rms = np.empty((N, C), np.float32)
    for s in range(0, N, chunk):
        w = np.asarray(W[s:s + chunk], dtype=np.float32)
        d = np.diff(w, axis=-1)
        out[s:s + chunk, :, 0] = (d == 0).mean(-1)
        out[s:s + chunk, :, 1] = ((w <= lo_lim) | (w >= hi_lim)).mean(-1)
        wc = w - w.mean(-1, keepdims=True)
        P = np.abs(np.fft.rfft(wc * hann, axis=-1)) ** 2
        pref = P[..., ref].sum(-1) + eps
        out[s:s + chunk, :, 2] = P[..., line].sum(-1) / pref
        out[s:s + chunk, :, 3] = P[..., hf].sum(-1) / pref
        out[s:s + chunk, :, 4] = P[..., lf].sum(-1) / pref
        log_rms[s:s + chunk] = 0.5 * np.log(np.mean(wc ** 2, -1) + eps)
        out[s:s + chunk, :, 6] = kurtosis(wc, axis=-1, fisher=True, bias=True)
        # neighbour correlation along each longitudinal chain
        z = wc / (np.linalg.norm(wc, axis=-1, keepdims=True) + 1e-9)
        nc = np.zeros(z.shape[:2], np.float32)
        for chain in CHAINS:
            ch = list(chain)
            for i, c in enumerate(ch):
                nb = [ch[j] for j in (i - 1, i + 1) if 0 <= j < len(ch)]
                cors = [np.abs((z[:, c] * z[:, n]).sum(-1)) for n in nb]
                nc[:, c] = np.median(np.stack(cors), 0)
        out[s:s + chunk, :, 7] = nc

    med = np.median(log_rms, 0, keepdims=True)
    mad = np.median(np.abs(log_rms - med), 0, keepdims=True) * 1.4826 + 1e-6
    out[:, :, 5] = (log_rms - med) / mad
    np.nan_to_num(out, copy=False, nan=0.0, posinf=1e6, neginf=-1e6)
    return out
