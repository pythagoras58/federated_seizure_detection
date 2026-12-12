"""Held-out artifact family (added 9 Dec 2026 after the internal review, BEFORE any result
with it was seen). Answers the circularity concern: the quality indicators in q (flat,
clipping, 58-62 Hz mains, 45-100 Hz HF, 0.1-1 Hz LF, neighbour correlation) were designed
for the same six types that artifacts.py injects. These four types put their energy where
no indicator looks (inside 1-45 Hz, the denominator band of every ratio) and are mostly
common across neighbouring channels, so neighbour correlation does not drop either.

  slow   : 1.5-3 Hz sinusoid, amplitude slow_amp * s_c, 30-70% of channels, common phase
           (movement / rhythmic slow artifact; can mimic rhythmic delta seizure activity)
  emglo  : 15-40 Hz band-limited noise, sd emglo_sd * s_c, 30-70% of channels
           (muscle activity below the 45 Hz HF band)
  blink  : 0.3 s half-sine pulses every 1.5-4 s, amplitude blink_amp * s_c, on the four
           FP-derived channels (FP1-F7, FP1-F3, FP2-F4, FP2-F8)
  ecg    : 40 ms triangular spikes at 60-100 per minute, amplitude ecg_amp * s_c, all channels

Same episode logic as artifacts.inject (2-20 s episodes until time_frac of the recording is
covered, one type per episode), separate TYPES list so the standard family is unchanged.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy.signal import butter, sosfilt

TYPES_HELDOUT = ["slow", "emglo", "blink", "ecg"]
FP_CHANNELS = [0, 4, 8, 12]            # FP1-F7, FP1-F3, FP2-F4, FP2-F8 in CHANNELS_18 order


@dataclass
class HeldoutConfig:
    time_frac: float = 0.3
    dur_s: tuple = (2.0, 20.0)
    slow_amp: float = 4.0
    emglo_sd: float = 2.0
    blink_amp: float = 8.0
    ecg_amp: float = 2.0

    def to_dict(self):
        return asdict(self)


def inject_heldout(raw: np.ndarray, fs: float, rng: np.random.Generator, cfg: HeldoutConfig):
    """raw[C, T] uV -> (corrupted copy float32, type_map int8[T]: -1 clean, else TYPES_HELDOUT index)."""
    C, T = raw.shape
    out = raw.astype(np.float32).copy()
    tmap = np.full(T, -1, np.int8)
    if cfg.time_frac <= 0:
        return out, tmap
    med = np.median(raw, axis=1, keepdims=True)
    s = 1.4826 * np.median(np.abs(raw - med), axis=1) + 1e-6
    sos_lo = butter(4, [15, 40], btype="band", fs=fs, output="sos")
    covered, target = 0, cfg.time_frac * T
    while covered < target:
        n = int(rng.uniform(*cfg.dur_s) * fs)
        t0 = int(rng.integers(0, max(1, T - n)))
        sl = slice(t0, t0 + n)
        n = out[:, sl].shape[1]
        k = int(rng.integers(len(TYPES_HELDOUT)))
        typ = TYPES_HELDOUT[k]
        t = np.arange(n) / fs
        if typ == "slow":
            ch = rng.choice(C, int(rng.integers(int(0.3 * C), int(0.7 * C) + 1)), replace=False)
            f = rng.uniform(1.5, 3.0)
            out[ch, sl] += (cfg.slow_amp * s[ch, None] * np.sin(2 * np.pi * f * t + rng.uniform(0, 6.3))).astype(np.float32)
        elif typ == "emglo":
            ch = rng.choice(C, int(rng.integers(int(0.3 * C), int(0.7 * C) + 1)), replace=False)
            z = sosfilt(sos_lo, rng.standard_normal((len(ch), n)), axis=1)
            z /= z.std(axis=1, keepdims=True) + 1e-9
            out[ch, sl] += (cfg.emglo_sd * s[ch, None] * z).astype(np.float32)
        elif typ == "blink":
            w = int(0.3 * fs)
            pulse = np.sin(np.pi * np.arange(w) / w)
            p = int(rng.uniform(0, 1.0) * fs)
            while p + w <= n:
                out[FP_CHANNELS, t0 + p:t0 + p + w] += (cfg.blink_amp * s[FP_CHANNELS, None] * pulse).astype(np.float32)
                p += int(rng.uniform(1.5, 4.0) * fs)
        elif typ == "ecg":
            w = max(2, int(0.04 * fs))
            spike = np.r_[np.linspace(0, 1, w // 2, endpoint=False), np.linspace(1, 0, w - w // 2)]
            period = 60.0 / rng.uniform(60, 100)
            p = int(rng.uniform(0, period) * fs)
            while p + w <= n:
                out[:, t0 + p:t0 + p + w] += (cfg.ecg_amp * s[:, None] * spike).astype(np.float32)
                p += int(period * fs)
        tmap[sl] = k
        covered += n
    return out, tmap
