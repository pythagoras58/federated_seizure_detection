"""Gate 3: does quality gating cut false alarms on artifact-corrupted recordings?

Pre-specified 7 Dec 2026, BEFORE any continuous test result was seen
(docs/08_gate2_result_and_pivot.md section 4).

Models: Gate 2 main-stage global models (trained with 30% artifacts on 2 of 5 clients).
Primary method: B6 (fisher). fedavg and qtla are secondary.
Inputs: infer_continuous.py output, conditions `clean` and --cond (default art30).

Per run, everything is set on that fold's VALIDATION patients, CLEAN recordings only:
  event threshold  largest thr in 0.05..0.95 (step 0.01) with pooled validation event
                   sensitivity >= 0.80 (smoothing 10 s, causal); 0.05 if never reached
  tau_q            5th percentile of window quality q (label-free)
  tau_u            95th percentile of Laplace predictive SD (fisher/qtla only)
  temperature T    minimises validation window NLL (calibration only, not used for alarms)
Arms on TEST patients: none | q (alarm only where q >= tau_q) | u (lap_std <= tau_u) | qu.

Unit = test patient (each patient is tested in exactly one fold); FA/24h is averaged over
the 3 seeds, sensitivity pooled over seeds.
PRIMARY: condition --cond, B6, arm q vs none: FA/24h lower, one-sided Wilcoxon p < 0.05,
AND pooled event sensitivity drops by at most 0.05 -> PASS, else FAIL.
Secondary (reported, not gated): other arms, conditions and methods; latency; window-level
calibration (ECE, 15 equal-width bins; Brier) of MAP, temperature-scaled, Laplace and the
3-seed ensemble.

Usage:
  python scripts/gate3.py --cont <data>/continuous --cond art30
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tfei.eval.events import EventParams, score_patient  # noqa: E402
from tfei.runlog import mark_ok, start_run  # noqa: E402

THRS = np.round(np.arange(0.05, 0.951, 0.01), 2)
TARGET_SENS, SENS_GUARD, Q_PCT, U_PCT = 0.80, 0.05, 5, 95
ARMS = ["none", "q", "u", "qu"]
sig = lambda z: 1 / (1 + np.exp(-z))  # noqa: E731


def load(d: Path, pt: str, meta: dict) -> tuple[dict, list[dict]]:
    z = dict(np.load(d / f"{pt}.npz"))
    recs = []
    for j, m in enumerate(meta[pt]):
        k = z["file_idx"] == j
        recs.append(dict(p=sig(z["logit"][k]), start_s=z["start_s"][k], valid=z["valid"][k],
                         duration_s=m["duration_s"], seizures=m["seizures"]))
    return z, recs


def pick_threshold(val_recs: list[list[dict]], ep: EventParams) -> float:
    best = None
    for thr in THRS:
        e = EventParams(**{**ep.__dict__, "thr": float(thr)})
        tp = nsz = 0
        for recs in val_recs:
            s = score_patient(recs, e)
            tp, nsz = tp + s["tp"], nsz + s["n_sz"]
        if nsz and tp / nsz >= TARGET_SENS:
            best = float(thr)
    return best if best is not None else float(THRS[0])


def fit_temperature(logit, y) -> float:
    ts = np.exp(np.linspace(np.log(0.25), np.log(8), 200))
    nll = [np.mean(np.logaddexp(0, -np.where(y == 1, 1, -1) * logit / t)) for t in ts]
    return float(ts[int(np.argmin(nll))])


def ece(p, y, bins=15) -> float:
    b = np.minimum((p * bins).astype(int), bins - 1)
    return float(sum(abs(p[b == i].mean() - y[b == i].mean()) * (b == i).mean() for i in range(bins) if (b == i).any()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cont", type=Path, required=True)
    ap.add_argument("--cond", default="art30", help="corrupted condition label used for the gate")
    ap.add_argument("--extra-conds", nargs="*", default=[], help="further corrupted conditions (secondary)")
    ap.add_argument("--methods", nargs="*", default=["fisher", "fedavg", "qtla"])
    ap.add_argument("--primary", default="fisher")
    a = ap.parse_args()
    start_run(a.cont, "gate3", a)
    ep = EventParams()
    conds = ["clean", a.cond] + a.extra_conds
    runs = defaultdict(list)                      # method -> [(tag, info)]
    for d in sorted((a.cont / "clean").iterdir()):
        if (d / "done.json").exists():
            info = json.loads((d / "done.json").read_text())
            if info["method"] in a.methods and all((a.cont / c / d.name / "done.json").exists() for c in conds):
                runs[info["method"]].append((d.name, info))
    if a.primary not in runs:
        sys.exit(f"no complete {a.primary} runs for conditions {conds}")

    res = defaultdict(lambda: defaultdict(list))  # (method, cond, arm) -> pt -> [score per seed]
    calib = defaultdict(lambda: defaultdict(list))  # (method, cond) -> estimator -> (p, y) chunks
    ens = defaultdict(dict)                       # (method, cond, pt) -> seed -> (p, y)
    setup = []
    for method, rl in runs.items():
        for tag, info in rl:
            cm = json.loads((a.cont / "clean" / tag / "files.json").read_text())
            vz, vrecs = zip(*[load(a.cont / "clean" / tag, pt, cm) for pt in info["val"]])
            thr = pick_threshold(list(vrecs), ep)
            vq = np.concatenate([z["q"][z["valid"]] for z in vz])
            tau_q = float(np.percentile(vq, Q_PCT))
            lap = info["laplace"]
            tau_u = float(np.percentile(np.concatenate([z["lap_std"][z["valid"]] for z in vz]), U_PCT)) if lap else None
            vl = np.concatenate([z["logit"][z["y"] >= 0] for z in vz])
            vy = np.concatenate([z["y"][z["y"] >= 0] for z in vz])
            T = fit_temperature(vl, vy)
            setup.append(f"{tag}: thr {thr:.2f}  tau_q {tau_q:.3f}  tau_u {tau_u if tau_u is None else round(tau_u, 4)}  T {T:.2f}")
            e = EventParams(**{**ep.__dict__, "thr": thr})
            for cond in conds:
                meta = json.loads((a.cont / cond / tag / "files.json").read_text())
                for pt in info["test"]:
                    z, recs = load(a.cont / cond / tag, pt, meta)
                    gates = dict(none=None, q=z["q"] >= tau_q)
                    if lap:
                        gates["u"] = z["lap_std"] <= tau_u
                        gates["qu"] = gates["q"] & gates["u"]
                    for arm, g in gates.items():
                        res[(method, cond, arm)][pt].append(score_patient(recs, e, g))
                    k = (z["y"] >= 0) & z["valid"]
                    y = z["y"][k].astype(float)
                    calib[(method, cond)]["MAP"].append((sig(z["logit"][k]), y))
                    calib[(method, cond)]["TS"].append((sig(z["logit"][k] / T), y))
                    if lap:
                        calib[(method, cond)]["Laplace"].append((z["lap_mean"][k], y))
                    ens[(method, cond, pt)][info["seed"]] = (sig(z["logit"][k]), y)

    def agg(scores):
        tp, nsz = sum(s["tp"] for s in scores), sum(s["n_sz"] for s in scores)
        lat = [x for s in scores for x in s["latency"]]
        return dict(sens=tp / nsz if nsz else np.nan, fa24=float(np.mean([s["fa24"] for s in scores])),
                    tp=tp, nsz=nsz, lat=float(np.mean(lat)) if lat else np.nan)

    L = ["Gate 3: quality gating of alarms on corrupted continuous recordings (pre-specified 7 Dec 2026)",
         f"event params {ep.__dict__} (thr per run from validation), target val sensitivity {TARGET_SENS}", ""]
    L.append(f"{'method':<8}{'cond':<8}{'arm':<5}{'pts':>4}{'sens':>7}{'FA/24h mean':>13}{'median':>8}{'latency s':>11}")
    table = {}
    for (method, cond, arm), d in sorted(res.items(), key=lambda kv: (kv[0][0] != a.primary, kv[0])):
        per = {pt: agg(v) for pt, v in d.items()}
        table[(method, cond, arm)] = per
        tp = sum(v["tp"] for v in per.values()); nsz = sum(v["nsz"] for v in per.values())
        fa = np.array([v["fa24"] for v in per.values()])
        lat = np.nanmean([v["lat"] for v in per.values()])
        L.append(f"{method:<8}{cond:<8}{arm:<5}{len(per):>4}{tp / max(nsz, 1):>7.3f}{fa.mean():>13.2f}"
                 f"{np.median(fa):>8.2f}{lat:>11.1f}")
    L.append("")
    none, gq = table[(a.primary, a.cond, "none")], table[(a.primary, a.cond, "q")]
    pts = sorted(set(none) & set(gq))
    x, y = np.array([none[p]["fa24"] for p in pts]), np.array([gq[p]["fa24"] for p in pts])
    s_none = sum(none[p]["tp"] for p in pts) / max(1, sum(none[p]["nsz"] for p in pts))
    s_q = sum(gq[p]["tp"] for p in pts) / max(1, sum(gq[p]["nsz"] for p in pts))
    p = wilcoxon(y, x, alternative="less").pvalue if np.any(x != y) else 1.0
    ok = (y.mean() < x.mean()) and p < 0.05 and (s_none - s_q) <= SENS_GUARD
    L.append(f"PRIMARY ({a.primary}, {a.cond}, q vs none, {len(pts)} test patients): FA/24h {x.mean():.2f} -> "
             f"{y.mean():.2f} (lower in {int((y < x).sum())}/{len(pts)}), one-sided Wilcoxon p = {p:.4f}; "
             f"sensitivity {s_none:.3f} -> {s_q:.3f} (guard drop <= {SENS_GUARD})  -> {'PASS' if ok else 'FAIL'}")
    L += ["", "Window-level calibration on test patients (labelled windows, true prevalence)",
          f"{'method':<8}{'cond':<8}{'estimator':<10}{'ECE':>8}{'Brier':>8}"]
    for (method, cond), est in sorted(calib.items()):
        groups = dict(est)
        e_chunks = []
        for (m2, c2, pt), seeds in ens.items():
            if m2 == method and c2 == cond and len(seeds) > 1:
                ps = [v[0] for v in seeds.values()]
                if len({len(q) for q in ps}) == 1:
                    e_chunks.append((np.mean(ps, 0), next(iter(seeds.values()))[1]))
        if e_chunks:
            groups["Ensemble"] = e_chunks
        for name, ch in groups.items():
            pp = np.concatenate([c[0] for c in ch]); yy = np.concatenate([c[1] for c in ch])
            L.append(f"{method:<8}{cond:<8}{name:<10}{ece(pp, yy):>8.4f}{np.mean((pp - yy) ** 2):>8.4f}")
    L += ["", "Per-run settings (from validation, clean):"] + setup
    L += ["", f"Per-patient FA/24h ({a.primary}, {a.cond}): " +
          ", ".join(f"{p} {none[p]['fa24']:.1f}->{gq[p]['fa24']:.1f}" for p in pts)]
    txt = "\n".join(L)
    (a.cont / "gate3_report.txt").write_text(txt)
    print(txt)
    mark_ok()


if __name__ == "__main__":
    main()
