"""Analyses requested by the internal review (added 9 Dec 2026, after Gate 3 and its controls;
all secondary). Same B6 runs, thresholds, tau_q and event rules as scripts/gate3.py.

1. Gated-time accounting. Per condition and arm: fraction of recording time gated, false
   alarms per 24 h of total and of UNGATED time, seizures lying mostly (>= 50% of their
   duration) in gated time, and seizures detected without gating but lost with it.
2. Hard-rejection baseline on the model input (the 0.5-40 Hz robust-scaled signal):
   reject a window if any channel is flat (SD < 1e-3) or the largest absolute value over
   channels exceeds A.
     hard     A = 95th percentile on the run's clean validation windows (as tau_q = 5th pct of q)
     hard_m   A chosen per test patient and run so that the rejected fraction equals the
              q-gate's (uses test data: an oracle match that favours the baseline)
3. Per artifact type (corrupted conditions): artifact type maps are REPLAYED from the
   deterministic generator and checked against the stored per-window art_frac (abort for
   that condition if they disagree). Reports, per type, the fraction of windows gated by q and
   by hard, and false alarms per 24 h attributed to each type (an alarm is attributed to the
   type that dominates the 10 smoothing windows before it, else 'clean').
4. Patient bootstrap (2000 draws) 95% intervals for the change in mean FA/24h and in pooled
   sensitivity (gated minus ungated) per condition and arm.
Per test patient one-sided Wilcoxon: q < hard, q < hard_m.

Added 9 Dec 2026 after the second internal review (written before any of these results; only
with --extended, report written to --report, default gate3_review_report.txt):
5. hard_f  hard OR any channel whose mains (line_ratio) or high-frequency (hf_ratio) indicator
           is at or beyond the run's quality-model upper breakpoint b (its score g = 0):
           a binary rejection rule that has the frequency indicators q uses.
   u_m     uncertainty gate (Laplace predictive SD) matched per test patient and run to the
           q-gate's rejected fraction (conditions with Laplace samples only).
6. Chance-level event sensitivity: seizure annotations of each recording circularly shifted
   by 10 random offsets (>= 600 s from either end; recordings < 1200 s keep no seizures),
   arms none and q.
7. False alarms at fixed pooled sensitivity (0.4, 0.5, 0.6) on a common-threshold sweep
   (0.05..0.95, step 0.05), q minus none, patient bootstrap 95% intervals.
New parts draw from a separate RNG so sections 1-4 reproduce the first report exactly.

Added 10 Dec 2026 after the fifth internal review (written before any of these results; only
with --extended2, independent of --extended; own RNG):
8. q8: the quality score with all eight original indicators (rms_z and kurt kept), same quality
   model breakpoints and the same tau rule (5th percentile on clean validation windows).
   Checks first that the six-indicator score recomputed from the stored indicators equals the
   stored q. Shows how much of q's sparing of seizures depends on the post-label revision.
9. Budget sweep: per test patient and run, each rule rejects its worst 5/10/20/30/50/70% of valid
   windows (q: lowest q; q8: lowest q8; amp: largest input amplitude, flat channels first;
   u: largest Laplace SD where available). FA/24h and pooled sensitivity per budget; patient
   bootstrap 95% intervals of q minus each other rule.

Conditions: --cond label=processed_dir[:family:time_frac:seed] ; clean needs no family.
Writes <cont>/gate3_review_report.txt and a feature cache <cont>/review_cache/ (resumable).

Usage (server):
  python scripts/gate3_review.py --cont <data>/continuous --raw <raw> \
     --cond clean=<data>/processed --cond art30=<data>/processed_art30:standard:0.3:4242 \
     --cond art160=<data>/processed_art160:standard:1.6:4242 \
     --cond heldout30=<data>/processed_heldout30:heldout:0.3:5252
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import warnings
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_corrupted_processed import corrupt, job_ids  # noqa: E402
from gate3 import Q_PCT, load, pick_threshold  # noqa: E402
from tfei.data.artifacts import TYPES  # noqa: E402
from tfei.data.artifacts_heldout import TYPES_HELDOUT  # noqa: E402
from tfei.data.chbmit import load_edf_18  # noqa: E402
from tfei.data.quality import QUALITY_INDICATORS, QualityModel, badness  # noqa: E402
from tfei.data.sqi import INDICATORS  # noqa: E402
from tfei.eval.events import WIN_S, EventParams, events_from_alarm, score_patient, smooth  # noqa: E402
from tfei.runlog import mark_ok, start_run  # noqa: E402

WIN, HOP, FLAT_SD, HARD_PCT, NBOOT = 512, 128, 1e-3, 95, 2000
ARMS = ["none", "q", "hard", "hard_m"]
EXT_ARMS = ["hard_f", "u_m"]
FREQ_IND = ["line_ratio", "hf_ratio"]
SWEEP = np.round(np.arange(0.05, 0.951, 0.05), 2)
TARGET_SENS = [0.4, 0.5, 0.6]
N_SHIFT, SHIFT_MARGIN = 10, 600.0
BUDGETS = [0.05, 0.10, 0.20, 0.30, 0.50, 0.70]
RULES = ["q", "q8", "amp", "u"]


def load_sqi(cdir: Path, case: dict, meta_pt: list) -> np.ndarray:
    return np.concatenate([np.load(cdir / case[m["file"]] / f"{Path(m['file']).stem}_win.npz")["sqi"][:m["n"]]
                           for m in meta_pt])


def freq_bad(cdir: Path, case: str, meta_pt: list, b: np.ndarray) -> np.ndarray:
    """Per window: any channel with a FREQ_IND badness >= b (quality-model score 0)."""
    idx = [INDICATORS.index(n) for n in FREQ_IND]
    out = []
    for m in meta_pt:
        sqi = np.load(cdir / case[m["file"]] / f"{Path(m['file']).stem}_win.npz")["sqi"][:m["n"]]
        out.append((badness(sqi)[..., idx] >= b[idx]).any(axis=(1, 2)))
    return np.concatenate(out)


def match_gate(score_bad: np.ndarray, v: np.ndarray, k: int) -> np.ndarray:
    """Gate (True = keep) rejecting the k valid windows with the largest score_bad."""
    keep = np.ones(len(score_bad), bool)
    if k > 0:
        iv = np.flatnonzero(v)
        keep[iv[np.argsort(-score_bad[iv], kind="stable")[:k]]] = False
    return keep


def shifted(recs, rng):
    """Copies of recs with seizures circularly shifted by one random offset per recording."""
    out = []
    for r in recs:
        D = r["duration_s"]
        if D < 2 * SHIFT_MARGIN:
            out.append({**r, "seizures": []})
            continue
        o = rng.uniform(SHIFT_MARGIN, D - SHIFT_MARGIN)
        sz = []
        for on, of in r["seizures"]:
            a, b = (on + o) % D, (of + o) % D
            if b > a:                                  # drop a seizure that would wrap around the end
                sz.append((a, b))
        out.append({**r, "seizures": sz})
    return out


def parse_cond(s):
    lab, rest = s.split("=", 1)
    parts = rest.rsplit(":", 3)                   # from the right: Windows paths contain a colon
    if len(parts) < 4 or parts[1] not in ("standard", "heldout"):
        return lab, dict(dir=Path(rest), family=None)
    return lab, dict(dir=Path(parts[0]), family=parts[1], frac=float(parts[2]), seed=int(parts[3]))


def features(cache: Path, cdir: Path, pt: str, meta: list, fids: dict, raw_root: Path, cinfo: dict) -> dict:
    """Per window (same windows as infer_continuous): amp = max |x| over channels and samples,
    flat = any channel SD < FLAT_SD, tdom = dominant artifact type (-1 clean), check = replayed
    artifact fraction (for verification against art_frac)."""
    f = cache / f"{pt}.npz"
    if f.exists():
        return dict(np.load(f))
    cols = defaultdict(list)
    for m in meta:
        case = fids[m["file"]][1]
        stem = Path(m["file"]).stem
        sig = np.load(cdir / case / f"{stem}_sig.npy", mmap_mode="r")
        n = m["n"]
        for s0 in range(0, n, 4096):
            s1 = min(n, s0 + 4096)
            x = np.lib.stride_tricks.sliding_window_view(sig[:, s0 * HOP:(s1 - 1) * HOP + WIN], WIN, axis=1)[:, ::HOP]
            x = x.astype(np.float32)
            with warnings.catch_warnings(), np.errstate(invalid="ignore"):
                warnings.simplefilter("ignore", RuntimeWarning)
                cols["amp"].append(np.nanmax(np.abs(x), axis=(0, 2)))
                cols["flat"].append((np.nanstd(x, axis=2) < FLAT_SD).any(axis=0))
        start = np.load(cdir / case / f"{stem}_win.npz")["start_s"][:n]
        if cinfo["family"]:
            loaded = load_edf_18(raw_root / case / m["file"])
            raw, fs = loaded[0], loaded[1]
            _, tmap = corrupt(raw, fs, cinfo["seed"], fids[m["file"]][0], cinfo["frac"], cinfo["family"])
            w = int(WIN_S * fs)
            ntyp = len(TYPES_HELDOUT if cinfo["family"] == "heldout" else TYPES)
            td, ck = np.empty(n, np.int8), np.empty(n, np.float32)
            for j, s in enumerate(start):
                seg = tmap[int(s * fs):int(s * fs) + w]
                ck[j] = (seg >= 0).mean()
                c = np.bincount(seg[seg >= 0], minlength=ntyp)
                td[j] = int(c.argmax()) if c.sum() >= len(seg) / 2 else -1
            cols["tdom"].append(td)
            cols["check"].append(ck)
        else:
            cols["tdom"].append(np.full(n, -1, np.int8))
            cols["check"].append(np.zeros(n, np.float32))
    out = {k: np.concatenate(v) for k, v in cols.items()}
    cache.mkdir(parents=True, exist_ok=True)
    tmp = cache / f"{pt}_tmp.npz"
    with open(tmp, "wb") as fh:
        np.savez(fh, **out)
    os.replace(tmp, f)
    return out


def _features_job(args):
    features(*args)
    return True


def detail(recs, ep, gate, tdom):
    """Like score_patient, plus per-seizure hits and the artifact type behind each false alarm."""
    hits, fa_types, off = [], [], 0
    for r in recs:
        n = len(r["p"])
        ps = smooth(np.where(r["valid"], r["p"], 0.0), ep.smooth)
        alarm = (ps >= ep.thr) & r["valid"]
        if gate is not None:
            alarm &= gate[off:off + n]
        evs = events_from_alarm(alarm, r["start_s"], ep)
        ext = [(on - ep.pre_s, of + ep.post_s) for on, of in r["seizures"]]
        h = [False] * len(ext)
        dec = r["start_s"] + WIN_S
        td = tdom[off:off + n]
        for s, e in evs:
            ov = [j for j, (a, b) in enumerate(ext) if s < b and e > a]
            for j in ov:
                h[j] = True
            if not ov:
                i = int(np.searchsorted(dec, s - 1e-6))
                w = td[max(0, i - ep.smooth + 1):i + 1]
                c = np.bincount(w[w >= 0] + 0, minlength=1) if (w >= 0).any() else None
                fa_types.append(int(c.argmax()) if c is not None and (w >= 0).sum() * 2 >= len(w) else -1)
        hits += h
        off += n
    return hits, fa_types


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cont", type=Path, required=True)
    ap.add_argument("--raw", type=Path, required=True)
    ap.add_argument("--cond", action="append", required=True)
    ap.add_argument("--method", default="fisher")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max-files", type=int, default=0, help="smoke test only: as given to build_corrupted_processed")
    ap.add_argument("--extended", action="store_true", help="add sections 5-7 (second review)")
    ap.add_argument("--report", default="gate3_review_report.txt")
    ap.add_argument("--extended2", action="store_true", help="add sections 8-9 (fifth review)")
    a = ap.parse_args()
    conds = dict(parse_cond(c) for c in a.cond)
    assert "clean" in conds and conds["clean"]["family"] is None, "need --cond clean=<processed>"
    start_run(a.cont, "gate3_review", a)
    rng = np.random.default_rng(a.seed)
    rng2 = np.random.default_rng([a.seed, 2])
    X = defaultdict(lambda: defaultdict(list))                 # extended arms, same layout as R
    CH = defaultdict(lambda: np.zeros(2))                      # (cond, arm) -> [chance tp, n sz]
    SW = defaultdict(lambda: defaultdict(list))                # (cond, arm) -> pt -> [array(len(SWEEP), 3): fp, tp, nsz] per run, hours
    wtype_f = defaultdict(lambda: defaultdict(lambda: np.zeros(2)))  # cond -> type -> [n, hard_f gated]
    case_of = {f: c for f, (_, c) in job_ids(conds["clean"]["dir"], a.max_files).items()}
    rng3 = np.random.default_rng([a.seed, 3])
    Q8 = defaultdict(lambda: defaultdict(list))                # (cond, arm in none/q/q8) -> pt -> runs
    BS = defaultdict(lambda: defaultdict(list))                # (cond, rule, budget) -> pt -> runs
    qcheck = [0.0]
    fids = job_ids(conds["clean"]["dir"], a.max_files)
    ep = EventParams()
    runs = []
    for d in sorted((a.cont / "clean").iterdir()):
        if (d / "done.json").exists():
            info = json.loads((d / "done.json").read_text())
            if info["method"] == a.method and all((a.cont / c / d.name / "done.json").exists() for c in conds):
                runs.append((d.name, info))
    print(f"{len(runs)} {a.method} runs, conditions {list(conds)}", flush=True)
    if not runs:
        sys.exit("no complete runs")

    # precompute the feature cache in parallel (clean: validation and test patients; others: test)
    jobs = {}
    for tag, info in runs:
        for cond in conds:
            meta = json.loads((a.cont / cond / tag / "files.json").read_text())
            for pt in (info["val"] + info["test"]) if cond == "clean" else info["test"]:
                if not (a.cont / "review_cache" / cond / f"{pt}.npz").exists():
                    jobs[(cond, pt)] = (a.cont / "review_cache" / cond, conds[cond]["dir"], pt, meta[pt], fids, a.raw, conds[cond])
    print(f"feature cache: {len(jobs)} (condition, patient) items to compute, {a.workers} workers", flush=True)
    with ProcessPoolExecutor(a.workers) as ex:
        for (cond, pt), _ in zip(jobs, ex.map(_features_job, jobs.values())):
            print(f"  features {cond} {pt}", flush=True)

    feat = {}

    def F(cond, pt, meta):
        if (cond, pt) not in feat:
            feat[(cond, pt)] = features(a.cont / "review_cache" / cond, conds[cond]["dir"], pt, meta[pt], fids,
                                        a.raw, conds[cond])
        return feat[(cond, pt)]

    # per (cond, arm): pt -> list over runs of dict(fp, hours, gated_h, tp, nsz, lost, mostly_gated)
    R = defaultdict(lambda: defaultdict(list))
    fa_by_type = defaultdict(lambda: defaultdict(float))       # (cond, arm) -> type -> FA count
    win_by_type = defaultdict(lambda: defaultdict(lambda: np.zeros(3)))  # cond -> type -> [n, q-gated, hard-gated]
    hours_by_cond = defaultdict(float)
    verify = {}
    for tag, info in runs:
        cm = json.loads((a.cont / "clean" / tag / "files.json").read_text())
        vz, vrecs = zip(*[load(a.cont / "clean" / tag, pt, cm) for pt in info["val"]])
        thr = pick_threshold(list(vrecs), ep)
        tau_q = float(np.percentile(np.concatenate([z["q"][z["valid"]] for z in vz]), Q_PCT))
        vamp = np.concatenate([F("clean", pt, cm)["amp"][z["valid"]] for pt, z in zip(info["val"], vz)])
        A = float(np.nanpercentile(vamp, HARD_PCT))
        e = EventParams(**{**ep.__dict__, "thr": thr})
        if a.extended or a.extended2:
            qmj = json.loads((Path(info["run_dir"]) / "quality_model.json").read_text())
            b_hi = np.array([qmj[n]["b"] for n in INDICATORS], np.float32)
        if a.extended2:
            qm8 = QualityModel()
            qm8.a = np.array([qmj[n]["a"] for n in INDICATORS]); qm8.b = np.array([qmj[n]["b"] for n in INDICATORS])
            vq8 = []
            for pt, z in zip(info["val"], vz):
                s = load_sqi(conds["clean"]["dir"], case_of, cm[pt])
                vq8.append(qm8.q(s, use=INDICATORS)[0][z["valid"]])
            tau8 = float(np.percentile(np.concatenate(vq8), Q_PCT))
        for cond in conds:
            meta = json.loads((a.cont / cond / tag / "files.json").read_text())
            for pt in info["test"]:
                z, recs = load(a.cont / cond / tag, pt, meta)
                ft = F(cond, pt, meta)
                assert len(ft["amp"]) == len(z["q"]), (cond, pt, len(ft["amp"]), len(z["q"]))
                if conds[cond]["family"]:
                    verify[cond] = max(verify.get(cond, 0.0), float(np.max(np.abs(ft["check"] - z["art_frac"]))))
                v = z["valid"]
                g = dict(none=None, q=z["q"] >= tau_q, hard=~(ft["flat"] | (ft["amp"] > A)))
                k_q = int((~g["q"] & v).sum())
                nf = ft["flat"] & v
                rest = np.sort(ft["amp"][v & ~nf])[::-1]
                Am = rest[k_q - nf.sum() - 1] if 0 < k_q - nf.sum() <= len(rest) else np.inf
                g["hard_m"] = ~(ft["flat"] | (ft["amp"] >= Am)) if np.isfinite(Am) else ~ft["flat"]
                hours = sum(r["duration_s"] for r in recs) / 3600
                base_hits, _ = detail(recs, e, None, ft["tdom"])
                for arm in ARMS:
                    gate = g[arm]
                    sc = score_patient(recs, e, gate)
                    hits, ftypes = detail(recs, e, gate, ft["tdom"])
                    assert sum(hits) == sc["tp"] and len(ftypes) == sc["fp"], (tag, cond, pt, arm)
                    gfrac = 0.0 if gate is None else float((~gate & v).sum() / max(1, v.sum()))
                    # seizures mostly in gated time
                    mg, off = 0, 0
                    if gate is not None:
                        for r in recs:
                            n = len(r["p"])
                            gg, st = gate[off:off + n], r["start_s"]
                            for on, of in r["seizures"]:
                                k = (st >= on) & (st + WIN_S <= of)
                                mg += int(k.any() and (~gg[k]).mean() >= 0.5)
                            off += n
                    R[(cond, arm)][pt].append(dict(fp=sc["fp"], hours=hours, gated_h=gfrac * hours, tp=sc["tp"],
                                                   nsz=sc["n_sz"], mostly_gated=mg,
                                                   lost=sum(b and not h for b, h in zip(base_hits, hits))))
                    for t in ftypes:
                        fa_by_type[(cond, arm)][t] += 1
                hours_by_cond[cond] += hours
                if conds[cond]["family"]:
                    td = ft["tdom"][v]
                    for t in np.unique(td):
                        k = td == t
                        win_by_type[cond][int(t)] += [k.sum(), (~g["q"][v][k]).sum(), (~g["hard"][v][k]).sum()]
                if a.extended:
                    xg = {"hard_f": g["hard"] & ~freq_bad(conds[cond]["dir"], case_of, meta[pt], b_hi)}
                    if np.isfinite(z["lap_std"][v]).all():
                        xg["u_m"] = match_gate(z["lap_std"], v, k_q)
                    for arm, gate in xg.items():
                        sc = score_patient(recs, e, gate)
                        hits, _ = detail(recs, e, gate, ft["tdom"])
                        gfrac = float((~gate & v).sum() / max(1, v.sum()))
                        X[(cond, arm)][pt].append(dict(fp=sc["fp"], hours=hours, gated_h=gfrac * hours, tp=sc["tp"],
                                                       nsz=sc["n_sz"], mostly_gated=0,
                                                       lost=sum(b_ and not h for b_, h in zip(base_hits, hits))))
                    if conds[cond]["family"]:
                        td = ft["tdom"][v]
                        for t in np.unique(td):
                            k = td == t
                            wtype_f[cond][int(t)] += [k.sum(), (~xg["hard_f"][v][k]).sum()]
                    for arm in ("none", "q"):
                        gate = g[arm]
                        for _ in range(N_SHIFT):
                            sc = score_patient(shifted(recs, rng2), e, gate)
                            CH[(cond, arm)] += [sc["tp"], sc["n_sz"]]
                        rows = []
                        for th in SWEEP:
                            sc = score_patient(recs, EventParams(**{**ep.__dict__, "thr": float(th)}), gate)
                            rows.append((sc["fp"], sc["tp"], sc["n_sz"]))
                        SW[(cond, arm)][pt].append((np.array(rows, float), hours))
                if a.extended2:
                    sqi = load_sqi(conds[cond]["dir"], case_of, meta[pt])
                    q6 = qm8.q(sqi, use=QUALITY_INDICATORS)[0]
                    qcheck[0] = max(qcheck[0], float(np.max(np.abs(q6 - z["q"]))))
                    q8 = qm8.q(sqi, use=INDICATORS)[0]
                    base_tp = score_patient(recs, e, None)["tp"]
                    for arm, gate in (("none", None), ("q", g["q"]), ("q8", q8 >= tau8)):
                        sc = score_patient(recs, e, gate)
                        gfrac = 0.0 if gate is None else float((~gate & v).sum() / max(1, v.sum()))
                        Q8[(cond, arm)][pt].append(dict(fp=sc["fp"], hours=hours, gated_h=gfrac * hours, tp=sc["tp"],
                                                        nsz=sc["n_sz"], lost=base_tp - sc["tp"]))
                    amp_bad = np.where(ft["flat"], np.inf, ft["amp"])
                    bad = {"q": -z["q"], "q8": -q8, "amp": amp_bad}
                    if np.isfinite(z["lap_std"][v]).all():
                        bad["u"] = z["lap_std"]
                    nv = int(v.sum())
                    for rule, sb in bad.items():
                        for bgt in BUDGETS:
                            sc = score_patient(recs, e, match_gate(sb, v, int(round(bgt * nv))))
                            BS[(cond, rule, bgt)][pt].append(dict(fp=sc["fp"], hours=hours, tp=sc["tp"], nsz=sc["n_sz"]))
        print(f"  {tag}: thr {thr:.2f} tau_q {tau_q:.3f} A {A:.2f}" + (f" tau_q8 {tau8:.3f}" if a.extended2 else ""), flush=True)

    def tnames(cond):
        fam = conds[cond]["family"]
        return {-1: "clean", **dict(enumerate(TYPES_HELDOUT if fam == "heldout" else TYPES))}

    def summ(cond, arm, pts=None):
        d = R[(cond, arm)]
        pts = sorted(d) if pts is None else pts
        fa24 = np.array([np.mean([24 * x["fp"] / x["hours"] for x in d[p]]) for p in pts])
        fa24u = np.array([np.mean([24 * x["fp"] / max(1e-9, x["hours"] - x["gated_h"]) for x in d[p]]) for p in pts])
        tp = sum(x["tp"] for p in pts for x in d[p]); nsz = sum(x["nsz"] for p in pts for x in d[p])
        gh = sum(x["gated_h"] for p in pts for x in d[p]); h = sum(x["hours"] for p in pts for x in d[p])
        return dict(fa24=fa24, fa24u=fa24u, sens=tp / max(1, nsz), gated=gh / h, nsz=nsz,
                    mg=sum(x["mostly_gated"] for p in pts for x in d[p]), lost=sum(x["lost"] for p in pts for x in d[p]))

    L = ["Gate 3 review analyses (secondary, added 9 Dec 2026 after the internal review)",
         f"method {a.method}, {len(runs)} runs; counts of seizures are summed over the 3 seeds", ""]
    for cond, v in verify.items():
        L.append(f"artifact replay check {cond}: max |replayed - stored art_frac| = {v:.2e} "
                 f"({'OK' if v < 1e-6 else 'MISMATCH: per-type results for this condition are invalid'})")
    L += ["", "1-2. Arms (FA/24h of total time; FA/24h of ungated time; seizures summed over seeds)",
          f"{'cond':<10}{'arm':<8}{'sens':>7}{'FA/24h':>8}{'median':>8}{'FA/24h ungated':>16}{'% gated':>9}"
          f"{'sz mostly gated':>17}{'sz lost':>9}{'n sz':>6}"]
    for cond in conds:
        for arm in ARMS:
            s = summ(cond, arm)
            L.append(f"{cond:<10}{arm:<8}{s['sens']:>7.3f}{s['fa24'].mean():>8.2f}{np.median(s['fa24']):>8.2f}"
                     f"{s['fa24u'].mean():>16.2f}{100 * s['gated']:>9.1f}{s['mg']:>17d}{s['lost']:>9d}{s['nsz']:>6d}")
        L.append("")
    L.append("Per test patient, one-sided Wilcoxon on FA/24h (total time):")
    for cond in conds:
        q = summ(cond, "q")
        for ctrl in ("none", "hard", "hard_m"):
            c = summ(cond, ctrl)
            p = wilcoxon(q["fa24"], c["fa24"], alternative="less").pvalue if np.any(q["fa24"] != c["fa24"]) else 1.0
            L.append(f"  {cond:<10} q vs {ctrl:<7}: {q['fa24'].mean():.2f} vs {c['fa24'].mean():.2f}, q lower in "
                     f"{int((q['fa24'] < c['fa24']).sum())}/{len(q['fa24'])}, p = {p:.4f}")
    L += ["", f"4. Patient bootstrap ({NBOOT} draws), 95% intervals, arm minus no gating"]
    pts = sorted(R[(next(iter(conds)), "none")])
    for cond in conds:
        for arm in ("q", "hard", "hard_m"):
            dfa, dse = [], []
            for _ in range(NBOOT):
                b = list(rng.choice(pts, len(pts)))
                s0, s1 = summ(cond, "none", b), summ(cond, arm, b)
                dfa.append(s1["fa24"].mean() - s0["fa24"].mean())
                dse.append(s1["sens"] - s0["sens"])
            s0, s1 = summ(cond, "none"), summ(cond, arm)
            L.append(f"  {cond:<10}{arm:<8} dFA/24h {s1['fa24'].mean() - s0['fa24'].mean():+7.2f} "
                     f"[{np.percentile(dfa, 2.5):+.2f}, {np.percentile(dfa, 97.5):+.2f}]   dSens {s1['sens'] - s0['sens']:+.3f} "
                     f"[{np.percentile(dse, 2.5):+.3f}, {np.percentile(dse, 97.5):+.3f}]")
    L += ["", "3. Per artifact type (windows dominated by the type; false alarms attributed by the 10 s before each alarm)"]
    for cond in conds:
        if not conds[cond]["family"]:
            continue
        names = tnames(cond)
        L.append(f"{cond}: {'type':<8}{'% windows':>10}{'% gated q':>11}{'% gated hard':>14}"
                 + "".join(f"{'FA/24h ' + arm:>15}" for arm in ARMS))
        tot = sum(v[0] for v in win_by_type[cond].values())
        nrun = len(runs)
        for t in sorted(names):
            w = win_by_type[cond].get(t, np.zeros(3))
            fa = [24 * fa_by_type[(cond, arm)].get(t, 0) / (hours_by_cond[cond] / 1) for arm in ARMS]
            L.append(f"{'':<{len(cond) + 2}}{names[t]:<8}{100 * w[0] / max(1, tot):>10.1f}"
                     f"{100 * w[1] / max(1, w[0]):>11.1f}{100 * w[2] / max(1, w[0]):>14.1f}" + "".join(f"{x:>15.2f}" for x in fa))
        L.append(f"   (FA/24h by type = attributed alarms per 24 h of test recording, pooled over {nrun} runs)")
    if a.extended:
        L += ["", "5. Extended arms (second review): hard_f = flat/amplitude OR mains/high-frequency indicator at its "
              "upper breakpoint; u_m = uncertainty gate matched to q's rejected fraction",
              f"{'cond':<10}{'arm':<8}{'sens':>7}{'FA/24h':>8}{'median':>8}{'FA/24h ungated':>16}{'% gated':>9}"
              f"{'sz lost':>9}{'n sz':>6}"]
        R2 = {**R, **X}

        def summ2(cond, arm, pts=None):
            d = R2[(cond, arm)]
            pts = sorted(d) if pts is None else pts
            fa24 = np.array([np.mean([24 * x["fp"] / x["hours"] for x in d[p]]) for p in pts])
            fa24u = np.array([np.mean([24 * x["fp"] / max(1e-9, x["hours"] - x["gated_h"]) for x in d[p]]) for p in pts])
            tp = sum(x["tp"] for p in pts for x in d[p]); nsz = sum(x["nsz"] for p in pts for x in d[p])
            gh = sum(x["gated_h"] for p in pts for x in d[p]); h = sum(x["hours"] for p in pts for x in d[p])
            return dict(fa24=fa24, fa24u=fa24u, sens=tp / max(1, nsz), gated=gh / h, nsz=nsz,
                        lost=sum(x["lost"] for p in pts for x in d[p]))
        for cond in conds:
            for arm in EXT_ARMS:
                if (cond, arm) not in X:
                    L.append(f"{cond:<10}{arm:<8}  n/a (no Laplace samples for this condition)")
                    continue
                s = summ2(cond, arm)
                L.append(f"{cond:<10}{arm:<8}{s['sens']:>7.3f}{s['fa24'].mean():>8.2f}{np.median(s['fa24']):>8.2f}"
                         f"{s['fa24u'].mean():>16.2f}{100 * s['gated']:>9.1f}{s['lost']:>9d}{s['nsz']:>6d}")
        L.append("Per test patient, one-sided Wilcoxon on FA/24h; bootstrap 95% interval of arm minus no gating:")
        for cond in conds:
            q = summ2(cond, "q")
            for arm in EXT_ARMS:
                if (cond, arm) not in X:
                    continue
                c = summ2(cond, arm)
                p = wilcoxon(q["fa24"], c["fa24"], alternative="less").pvalue if np.any(q["fa24"] != c["fa24"]) else 1.0
                dfa, dse = [], []
                for _ in range(NBOOT):
                    bb = list(rng2.choice(pts, len(pts)))
                    s0, s1 = summ2(cond, "none", bb), summ2(cond, arm, bb)
                    dfa.append(s1["fa24"].mean() - s0["fa24"].mean()); dse.append(s1["sens"] - s0["sens"])
                s0 = summ2(cond, "none")
                L.append(f"  {cond:<10} q vs {arm:<7}: {q['fa24'].mean():.2f} vs {c['fa24'].mean():.2f}, q lower in "
                         f"{int((q['fa24'] < c['fa24']).sum())}/{len(q['fa24'])}, p = {p:.4f};  {arm} dFA/24h "
                         f"{c['fa24'].mean() - s0['fa24'].mean():+.2f} [{np.percentile(dfa, 2.5):+.2f}, {np.percentile(dfa, 97.5):+.2f}]"
                         f", dSens {c['sens'] - s0['sens']:+.3f} [{np.percentile(dse, 2.5):+.3f}, {np.percentile(dse, 97.5):+.3f}]")
        for cond in conds:
            if conds[cond]["family"]:
                names = tnames(cond)
                L.append(f"  % windows gated by hard_f, {cond}: " + ", ".join(
                    f"{names[t]} {100 * w[1] / max(1, w[0]):.1f}" for t, w in sorted(wtype_f[cond].items())))
        L += ["", f"6. Chance-level event sensitivity (seizures circularly shifted, {N_SHIFT} offsets per recording "
              f"and run, >= {SHIFT_MARGIN:.0f} s from the ends)"]
        for cond in conds:
            for arm in ("none", "q"):
                tp, n = CH[(cond, arm)]
                L.append(f"  {cond:<10}{arm:<6} observed {summ(cond, arm)['sens']:.3f}   chance {tp / max(1, n):.3f}"
                         f"   (shifted seizures kept {int(n)} of {N_SHIFT * summ(cond, arm)['nsz']})")
        L += ["", "7. FA/24h at fixed pooled sensitivity (common threshold sweep 0.05..0.95 step 0.05, linear "
              "interpolation; mean over patients of the seed-mean); q minus none, patient bootstrap 95%"]

        def fa_at(cond, arm, pts, s_target):
            d = SW[(cond, arm)]
            fp = np.zeros(len(SWEEP)); tp = np.zeros(len(SWEEP)); nsz = np.zeros(len(SWEEP))
            fa = np.zeros(len(SWEEP))
            for p in pts:
                fa += np.mean([24 * rr[:, 0] / h for rr, h in d[p]], axis=0) / len(pts)
                for rr, _ in d[p]:
                    tp += rr[:, 1]; nsz += rr[:, 2]
            sens = tp / np.maximum(1, nsz)
            o = np.argsort(sens)
            if s_target is None:
                return (sens.min(), sens.max())
            if not (sens.min() <= s_target <= sens.max()):
                return np.nan
            return float(np.interp(s_target, sens[o], fa[o]))
        for cond in conds:
            for arm in ("none", "q"):
                lo, hi = fa_at(cond, arm, pts, None)
                L.append(f"  {cond:<10} {arm:<5} pooled sensitivity range over the sweep: {lo:.3f}-{hi:.3f}")
            for s_t in TARGET_SENS:
                f0, f1 = fa_at(cond, "none", pts, s_t), fa_at(cond, "q", pts, s_t)
                bs = []
                for _ in range(NBOOT):
                    bb = list(rng2.choice(pts, len(pts)))
                    bs.append(fa_at(cond, "q", bb, s_t) - fa_at(cond, "none", bb, s_t))
                bs = np.array(bs); bs = bs[np.isfinite(bs)]
                ci = (f"[{np.percentile(bs, 2.5):+.2f}, {np.percentile(bs, 97.5):+.2f}] ({len(bs)} finite draws)"
                      if len(bs) else "n/a")
                L.append(f"  {cond:<10} sens {s_t:.1f}: none {f0:7.2f}  q {f1:7.2f}  diff {f1 - f0:+7.2f} {ci}")
    if a.extended2:
        def s3(d, pts):
            fa = np.array([np.mean([24 * x["fp"] / x["hours"] for x in d[p]]) for p in pts])
            tp = sum(x["tp"] for p in pts for x in d[p]); n = sum(x["nsz"] for p in pts for x in d[p])
            return fa, tp / max(1, n)
        pts8 = sorted(Q8[(next(iter(conds)), "none")])
        L += ["", "8. Eight-indicator quality score q8 (rms_z and kurt kept; same breakpoints, tau = 5th pct on clean validation)",
              f"   check: max |q recomputed from stored indicators - stored q| = {qcheck[0]:.2e} "
              f"({'OK' if qcheck[0] < 1e-4 else 'MISMATCH: section 8 invalid'})",
              f"{'cond':<10}{'arm':<6}{'sens':>7}{'FA/24h':>8}{'median':>8}{'% gated':>9}{'sz lost':>9}"]
        for cond in conds:
            for arm in ("none", "q", "q8"):
                d = Q8[(cond, arm)]
                fa, se = s3(d, pts8)
                gh = sum(x["gated_h"] for p in pts8 for x in d[p]); h = sum(x["hours"] for p in pts8 for x in d[p])
                L.append(f"{cond:<10}{arm:<6}{se:>7.3f}{fa.mean():>8.2f}{np.median(fa):>8.2f}{100 * gh / h:>9.1f}"
                         f"{sum(x['lost'] for p in pts8 for x in d[p]):>9d}")
            fq, sq = s3(Q8[(cond, "q")], pts8); f8, s8 = s3(Q8[(cond, "q8")], pts8)
            p = wilcoxon(fq, f8, alternative="less").pvalue if np.any(fq != f8) else 1.0
            dse = []
            for _ in range(NBOOT):
                bb = list(rng3.choice(pts8, len(pts8)))
                dse.append(s3(Q8[(cond, "q8")], bb)[1] - s3(Q8[(cond, "q")], bb)[1])
            L.append(f"  {cond}: q vs q8 FA/24h {fq.mean():.2f} vs {f8.mean():.2f} (q lower in {int((fq < f8).sum())}/{len(fq)}, "
                     f"p = {p:.4f}); dSens q8 - q {s8 - sq:+.3f} [{np.percentile(dse, 2.5):+.3f}, {np.percentile(dse, 97.5):+.3f}]")
        L += ["", "9. Budget sweep: each rule rejects its worst fraction of valid windows per patient and run "
              "(FA/24h mean over patients; pooled sensitivity); q minus rule, patient bootstrap 95%"]
        for cond in conds:
            rules = [r for r in RULES if (cond, r, BUDGETS[0]) in BS]
            L.append(f"{cond}: {'budget':>7}" + "".join(f"{r + ' FA':>10}{r + ' sens':>10}" for r in rules))
            for bgt in BUDGETS:
                vals = {r: s3(BS[(cond, r, bgt)], pts8) for r in rules}
                L.append(f"{'':<{len(cond) + 2}}{bgt:>7.2f}" + "".join(f"{vals[r][0].mean():>10.2f}{vals[r][1]:>10.3f}" for r in rules))
            for r in rules:
                if r == "q":
                    continue
                for bgt in BUDGETS:
                    dfa, dse = [], []
                    for _ in range(NBOOT):
                        bb = list(rng3.choice(pts8, len(pts8)))
                        fq, sq = s3(BS[(cond, "q", bgt)], bb); fr, sr = s3(BS[(cond, r, bgt)], bb)
                        dfa.append(fq.mean() - fr.mean()); dse.append(sq - sr)
                    fq, sq = s3(BS[(cond, "q", bgt)], pts8); fr, sr = s3(BS[(cond, r, bgt)], pts8)
                    L.append(f"   q - {r:<4} budget {bgt:.2f}: dFA {fq.mean() - fr.mean():+7.2f} [{np.percentile(dfa, 2.5):+.2f}, "
                             f"{np.percentile(dfa, 97.5):+.2f}]  dSens {sq - sr:+.3f} [{np.percentile(dse, 2.5):+.3f}, {np.percentile(dse, 97.5):+.3f}]")
    txt = "\n".join(L)
    (a.cont / a.report).write_text(txt)
    print(txt)
    mark_ok()


if __name__ == "__main__":
    main()
