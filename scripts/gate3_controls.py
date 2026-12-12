"""Gate 3 controls (secondary, added 7 Dec 2026 after Gate 3 passed). Do the quality-gating
gains come from the quality score, or would any alarm suppression do the same?

Same runs, settings and test patients as scripts/gate3.py (B6 = fisher by default).

Control A, threshold shift (sensitivity-matched, deliberately favours the baseline):
  per run, the ungated detector's threshold is raised from the validation threshold to the
  smallest grid value at which its pooled TEST sensitivity is <= that of the q-gated
  detector. Uses test labels for the matching, i.e. an oracle advantage for the baseline.
  q-gating is credited only if it has fewer false alarms than this matched baseline.
Control B, shuffled gate: the q-gate mask of each recording is circularly shifted by a
  random offset (--shuffles draws). Same suppressed fraction and the same block structure,
  but no longer aligned with low-quality segments.
Per test patient (FA/24h averaged over seeds), one-sided Wilcoxon: q-gate < control.

Also writes the threshold sweep (pooled sensitivity and mean FA/24h per threshold, gated
and ungated, every condition) to gate3_sweep.csv for an FA-vs-sensitivity figure.

Usage:
  python scripts/gate3_controls.py --cont <data>/continuous
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from gate3 import Q_PCT, THRS, load, pick_threshold  # noqa: E402
from tfei.eval.events import EventParams, score_patient  # noqa: E402
from tfei.runlog import mark_ok, start_run  # noqa: E402


def pooled(scores):
    tp, n = sum(s["tp"] for s in scores), sum(s["n_sz"] for s in scores)
    return tp / n if n else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cont", type=Path, required=True)
    ap.add_argument("--method", default="fisher")
    ap.add_argument("--conds", nargs="*", default=["art30", "art160", "clean"])
    ap.add_argument("--shuffles", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    start_run(a.cont, "gate3_controls", a)
    rng = np.random.default_rng(a.seed)
    ep = EventParams()
    runs = []
    for d in sorted((a.cont / "clean").iterdir()):
        if (d / "done.json").exists():
            info = json.loads((d / "done.json").read_text())
            if info["method"] == a.method and all((a.cont / c / d.name / "done.json").exists() for c in a.conds):
                runs.append((d.name, info))
    print(f"{len(runs)} {a.method} runs")

    fa = defaultdict(lambda: defaultdict(list))      # (cond, arm) -> pt -> [fa24 per run]
    sens = defaultdict(list)                         # (cond, arm) -> [scores]
    sweep = defaultdict(list)                        # (cond, arm, thr) -> [scores]
    for tag, info in runs:
        cm = json.loads((a.cont / "clean" / tag / "files.json").read_text())
        vz, vrecs = zip(*[load(a.cont / "clean" / tag, pt, cm) for pt in info["val"]])
        thr = pick_threshold(list(vrecs), ep)
        tau_q = float(np.percentile(np.concatenate([z["q"][z["valid"]] for z in vz]), Q_PCT))
        for cond in a.conds:
            meta = json.loads((a.cont / cond / tag / "files.json").read_text())
            data = [(pt, *load(a.cont / cond / tag, pt, meta)) for pt in info["test"]]
            gates = {pt: z["q"] >= tau_q for pt, z, _ in data}
            at = lambda t, gate=None: {pt: score_patient(recs, EventParams(**{**ep.__dict__, "thr": float(t)}),  # noqa: E731
                                                         gates[pt] if gate else None) for pt, _, recs in data}
            s_none, s_q = at(thr), at(thr, True)
            # Control A: raise the ungated threshold until test sensitivity <= gated sensitivity
            target, s_match = pooled(s_q.values()), s_none
            for t in THRS[THRS >= thr]:
                s_match = at(t)
                if pooled(s_match.values()) <= target + 1e-12:
                    break
            # Control B: circularly shifted gate masks
            s_shuf = defaultdict(list)
            for _ in range(a.shuffles):
                for pt, z, recs in data:
                    g = np.empty_like(gates[pt])
                    for j in np.unique(z["file_idx"]):
                        k = np.flatnonzero(z["file_idx"] == j)
                        g[k] = np.roll(gates[pt][k], int(rng.integers(len(k))))
                    s_shuf[pt].append(score_patient(recs, EventParams(**{**ep.__dict__, "thr": thr}), g))
            for arm, sc in (("none", s_none), ("q", s_q), ("thr_matched", s_match)):
                for pt, s in sc.items():
                    fa[(cond, arm)][pt].append(s["fa24"])
                sens[(cond, arm)] += list(sc.values())
            for pt, ss in s_shuf.items():
                fa[(cond, "shuffled")][pt].append(float(np.mean([s["fa24"] for s in ss])))
                sens[(cond, "shuffled")] += ss          # pooled over draws: same ratio as one draw on average
            for t in THRS[::5]:
                for arm, g in (("none", None), ("q", True)):
                    sweep[(cond, arm, float(t))] += list(at(t, g).values())
        print(f"  {tag}: thr {thr:.2f} tau_q {tau_q:.3f}", flush=True)

    L = [f"Gate 3 controls ({a.method}; secondary, added after Gate 3 passed)", "",
         f"{'cond':<8}{'arm':<13}{'sens':>7}{'FA/24h mean':>13}{'median':>8}"]
    for cond in a.conds:
        for arm in ("none", "q", "thr_matched", "shuffled"):
            v = np.array([np.mean(x) for x in fa[(cond, arm)].values()])
            L.append(f"{cond:<8}{arm:<13}{pooled(sens[(cond, arm)]):>7.3f}{v.mean():>13.2f}{np.median(v):>8.2f}")
        L.append("")
    for cond in a.conds:
        q = fa[(cond, "q")]
        for ctrl in ("none", "thr_matched", "shuffled"):   # vs none on art30 repeats the Gate 3 primary test
            c = fa[(cond, ctrl)]
            pts = sorted(set(q) & set(c))
            x, y = np.array([np.mean(c[p]) for p in pts]), np.array([np.mean(q[p]) for p in pts])
            p = wilcoxon(y, x, alternative="less").pvalue if np.any(x != y) else 1.0
            L.append(f"{cond:<8} q vs {ctrl:<12}: FA/24h {y.mean():.2f} vs {x.mean():.2f}, q lower in "
                     f"{int((y < x).sum())}/{len(pts)} patients, one-sided Wilcoxon p = {p:.4f}")
    txt = "\n".join(L)
    (a.cont / "gate3_controls_report.txt").write_text(txt)
    with open(a.cont / "gate3_sweep.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["cond", "arm", "thr", "sens", "fa24_mean"])
        for (cond, arm, t), sc in sorted(sweep.items()):
            w.writerow([cond, arm, t, round(pooled(sc), 4), round(float(np.mean([s["fa24"] for s in sc])), 3)])
    print(txt)
    mark_ok()


if __name__ == "__main__":
    main()
