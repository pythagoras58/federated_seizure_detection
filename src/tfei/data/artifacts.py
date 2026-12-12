"""Synthetic EEG artifacts injected into RAW recordings (microvolts, 256 Hz) BEFORE
preprocessing, so the model input and the quality indicators are affected exactly as a
real artifact would affect them (docs/03 §5).

Artifacts arrive as episodes covering about `time_frac` of each recording, each
2-20 s long and of one type. Amplitudes are relative to each channel's robust standard
deviation s_c = 1.4826 * MAD of the clean recording.

  noise : white Gaussian, sd = noise_sd * s_c, all channels
  emg   : 20-100 Hz band-limited noise, sd = emg_sd * s_c, on 30-70% of channels
  line  : 60 Hz sinusoid, amplitude line_amp * s_c, all channels
  pop   : step of pop_amp * s_c decaying with tau 0.3 s, 1-2 channels, 1-3 pops
  flat  : 1-4 channels set to 0 uV (disconnected electrode)
  drift : 0.1-0.5 Hz sinusoid, amplitude drift_amp * s_c, 30-70% of channels
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy.signal import butter, sosfilt

TYPES = ["noise", "emg", "line", "pop", "flat", "drift"]


@dataclass
class ArtifactConfig:
    time_frac: float = 0.3
    dur_s: tuple = (2.0, 20.0)
    noise_sd: float = 1.0
    emg_sd: float = 2.0
    line_amp: float = 3.0
    pop_amp: float = 10.0
    drift_amp: float = 10.0

    def to_dict(self):
        return asdict(self)


def inject(raw: np.ndarray, fs: float, rng: np.random.Generator, cfg: ArtifactConfig):
    """raw[C, T] uV -> (corrupted copy float32, type_map int8[T]: -1 clean, else TYPES index)."""
    C, T = raw.shape
    out = raw.astype(np.float32).copy()
    tmap = np.full(T, -1, np.int8)
    if cfg.time_frac <= 0:
        return out, tmap
    med = np.median(raw, axis=1, keepdims=True)
    s = 1.4826 * np.median(np.abs(raw - med), axis=1) + 1e-6           # [C]
    sos_emg = butter(4, [20, min(100, fs / 2 - 1)], btype="band", fs=fs, output="sos")
    covered, target = 0, cfg.time_frac * T
    while covered < target:
        n = int(rng.uniform(*cfg.dur_s) * fs)
        t0 = int(rng.integers(0, max(1, T - n)))
        sl = slice(t0, t0 + n)
        n = out[:, sl].shape[1]
        k = int(rng.integers(len(TYPES)))
        typ = TYPES[k]
        t = np.arange(n) / fs
        if typ == "noise":
            out[:, sl] += (cfg.noise_sd * s[:, None] * rng.standard_normal((C, n))).astype(np.float32)
        elif typ == "emg":
            ch = rng.choice(C, int(rng.integers(int(0.3 * C), int(0.7 * C) + 1)), replace=False)
            z = sosfilt(sos_emg, rng.standard_normal((len(ch), n)), axis=1)
            z /= z.std(axis=1, keepdims=True) + 1e-9
            out[ch, sl] += (cfg.emg_sd * s[ch, None] * z).astype(np.float32)
        elif typ == "line":
            ph = rng.uniform(0, 2 * np.pi, (C, 1))
            out[:, sl] += (cfg.line_amp * s[:, None] * np.sin(2 * np.pi * 60 * t + ph)).astype(np.float32)
        elif typ == "pop":
            ch = rng.choice(C, int(rng.integers(1, 3)), replace=False)
            for _ in range(int(rng.integers(1, 4))):
                p0 = int(rng.integers(n))
                tail = np.exp(-np.arange(n - p0) / (0.3 * fs))
                sign = rng.choice([-1.0, 1.0])
                out[ch, t0 + p0:t0 + n] += (sign * cfg.pop_amp * s[ch, None] * tail).astype(np.float32)
        elif typ == "flat":
            ch = rng.choice(C, int(rng.integers(1, 5)), replace=False)
            out[ch, sl] = 0.0
        elif typ == "drift":
            ch = rng.choice(C, int(rng.integers(int(0.3 * C), int(0.7 * C) + 1)), replace=False)
            f = rng.uniform(0.1, 0.5)
            out[ch, sl] += (cfg.drift_amp * s[ch, None] * np.sin(2 * np.pi * f * t + rng.uniform(0, 6.3))).astype(np.float32)
        tmap[sl] = k
        covered += n
    return out, tmap
