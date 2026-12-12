"""Event-level scoring of continuous predictions (SzCORE-style "any overlap" rules).

Per recording: window outputs at 1 s hop -> moving average over `smooth` windows ->
alarm where smoothed p >= thr (and, if gating, the window is allowed) -> contiguous alarm
seconds form predicted events [start, end); events closer than `merge_s` are merged;
events longer than `max_s` are split (each piece counts once).
A seizure is detected if any event overlaps [onset - pre_s, offset + post_s].
A predicted event overlapping no such extended seizure is a false alarm.
Latency = event start - onset (clipped at 0) of the first overlapping event.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

WIN_S = 4.0


@dataclass
class EventParams:
    thr: float = 0.5
    smooth: int = 10        # windows (= seconds at 1 s hop)
    merge_s: float = 90.0
    max_s: float = 300.0
    pre_s: float = 30.0
    post_s: float = 60.0


def smooth(p: np.ndarray, k: int) -> np.ndarray:
    if k <= 1 or len(p) == 0:
        return p
    c = np.cumsum(np.r_[0.0, np.asarray(p, np.float64)])   # causal moving average (past windows only)
    i = np.arange(len(p))
    lo = np.maximum(0, i - k + 1)
    return (c[i + 1] - c[lo]) / (i + 1 - lo)


def events_from_alarm(alarm: np.ndarray, start_s: np.ndarray, ep: EventParams) -> list[tuple[float, float]]:
    """alarm[bool, n] per window starting at start_s -> list of (t0, t1) in seconds; the alarm
    is raised at the END of the window that triggered it (causal)."""
    if not alarm.any():
        return []
    idx = np.flatnonzero(alarm)
    t = start_s[idx] + WIN_S                      # decision time
    breaks = np.flatnonzero(np.diff(t) > 1.0 + 1e-6)
    ev = [(t[s], t[e] + 1.0) for s, e in zip(np.r_[0, breaks + 1], np.r_[breaks, len(t) - 1])]
    merged = [list(ev[0])]
    for s, e in ev[1:]:
        if s - merged[-1][1] < ep.merge_s:
            merged[-1][1] = e
        else:
            merged.append([s, e])
    out = []
    for s, e in merged:
        while e - s > ep.max_s:
            out.append((s, s + ep.max_s))
            s += ep.max_s
        out.append((s, e))
    return out


def score_recording(events, seizures, ep: EventParams) -> dict:
    ext = [(on - ep.pre_s, off + ep.post_s) for on, off in seizures]
    hit = [False] * len(seizures)
    lat = [None] * len(seizures)
    fp = 0
    for s, e in events:
        ov = [j for j, (a, b) in enumerate(ext) if s < b and e > a]
        if not ov:
            fp += 1
        for j in ov:
            if not hit[j]:
                hit[j] = True
                lat[j] = max(0.0, s - seizures[j][0])
    return dict(n_sz=len(seizures), tp=sum(hit), fp=fp, latency=[x for x in lat if x is not None])


def score_patient(recs: list[dict], ep: EventParams, gate: np.ndarray | None = None) -> dict:
    """recs: per recording dict(p, start_s, duration_s, seizures, valid); gate: optional bool
    array over the concatenated windows of all recordings (True = alarm allowed)."""
    tot = dict(n_sz=0, tp=0, fp=0, latency=[], hours=0.0)
    off = 0
    for r in recs:
        n = len(r["p"])
        ps = smooth(np.where(r["valid"], r["p"], 0.0), ep.smooth)
        alarm = (ps >= ep.thr) & r["valid"]
        if gate is not None:
            alarm &= gate[off:off + n]
        off += n
        s = score_recording(events_from_alarm(alarm, r["start_s"], ep), r["seizures"], ep)
        for k in ("n_sz", "tp", "fp"):
            tot[k] += s[k]
        tot["latency"] += s["latency"]
        tot["hours"] += r["duration_s"] / 3600
    tot["sens"] = tot["tp"] / tot["n_sz"] if tot["n_sz"] else float("nan")
    tot["fa24"] = 24 * tot["fp"] / tot["hours"]
    return tot
