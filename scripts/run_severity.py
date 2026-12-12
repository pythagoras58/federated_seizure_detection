"""Severity sweep (added 6 Dec 2026, after Gate 2 failed and the control showed that the
Gate 2 corruption -- 30% of time on 2 of 5 clients -- does not hurt FedAvg).

EXPLORATORY, decided after seeing Gate 2. Question: at what corruption level does FedAvg
actually degrade? Only there can quality-aware aggregation have anything to recover.

Cells: nominal artifact time fraction {0.3, 1.6} (episodes may overlap, so unique time
corrupted is ~1-exp(-frac): ~26% and ~80%) x corrupted clients {2, 3, 5 of 5}
(clients 0..k-1 of the balanced partition), FedAvg, all 6 folds, seed 0, Gate 2 recipe.
Reference: the clean FedAvg control runs (gate2/control, seed 0), paired by fold.

Pre-specified rule (selection on VALIDATION only; test reported but not used):
  a cell HARMS if clean - corrupted val AUPRC has mean >= 0.03 and corrupted is lower
  in >= 5 of 6 folds. The selected severity is the mildest harmful cell, ordered by the
  overall corrupted share (k/5 x unique time fraction). If no cell harms: quality weighting has
  nothing to recover at any tested level, and the paper reports that.

Cells whose artifact cache is missing are skipped with a message, so the 0.3 cells can
run while the 1.6 cache is still being built (scripts/build_artifact_cache.py
--time-frac 1.6 --out <cache>/s15_art160).

Usage:
  F:\\tfei_env\\Scripts\\python.exe scripts\\run_severity.py              (runs what it can, then reports)
  F:\\tfei_env\\Scripts\\python.exe scripts\\run_severity.py --report-only
"""
from __future__ import annotations

import argparse
import itertools
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_gate2 import PY, RECIPE, RUN_FL, finished  # noqa: E402
from tfei.runlog import mark_ok, start_run  # noqa: E402

FRACS, KS = [0.3, 1.6], [2, 3, 5]  # nominal; unique coverage ~1-exp(-frac): ~26% and ~80%
HARM_DROP, HARM_FOLDS = 0.03, 5


def share(frac, k):
    return k / 5 * (1 - np.exp(-frac))


def cell_tag(frac, k, fold, seed):
    return f"fedavg_art{round(frac * 100)}_k{k}_f{fold}_s{seed}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path(r"F:\tfei_data\severity"))
    ap.add_argument("--control", type=Path, default=Path(r"F:\tfei_data\gate2\control"))
    ap.add_argument("--cache-root", type=Path, default=Path(r"F:\tfei_data\cache"))
    ap.add_argument("--recipe", type=Path, default=RECIPE)
    ap.add_argument("--splits", type=Path, default=Path(r"F:\tfei_data\splits\splits.json"))
    ap.add_argument("--folds", nargs="*", type=int, default=[0, 1, 2, 3, 4, 5])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--report-only", action="store_true")
    ap.add_argument("passthrough", nargs=argparse.REMAINDER, help="extra args for run_fl.py after '--'")
    a = ap.parse_args()
    a.passthrough = [x for x in a.passthrough if x != "--"]
    missing = [p for p in (a.recipe, a.splits, a.control, a.cache_root / "s15") if not p.exists()]
    if missing:
        sys.exit("missing inputs (nothing run): " + ", ".join(map(str, missing)))
    a.root.mkdir(parents=True, exist_ok=True)
    start_run(a.root, "severity", a, inputs=[a.recipe])

    fails = 0
    if not a.report_only:
        for frac, k, fold in itertools.product(FRACS, KS, a.folds):
            cache = a.cache_root / f"s15_art{round(frac * 100)}"
            t = cell_tag(frac, k, fold, a.seed)
            n_done = len([p for p in cache.glob("*.npz") if not p.stem.endswith("_tmp")]) if cache.exists() else 0
            if n_done < 22:  # all 22 patients; a partly built cache must not be used
                print(f"[wait] {t}: {cache} not built yet ({n_done}/22 patients)")
                continue
            out = a.root / t
            if finished(out):
                print(f"[skip] {t} (done)")
                continue
            cmd = [PY, str(RUN_FL), "--method", "fedavg", "--partition", "quality", "--fold", str(fold),
                   "--seed", str(a.seed), "--recipe", str(a.recipe), "--splits", str(a.splits), "--out", str(out),
                   "--cache", str(a.cache_root / "s15"), "--art-cache", str(cache),
                   "--art-clients", *map(str, range(k))] + a.passthrough
            print(f"[run ] {t}", flush=True)
            r = subprocess.run(cmd, capture_output=True, text=True)
            s = finished(out)
            if r.returncode != 0 or s is None:
                print(f"[FAIL] {t} exit {r.returncode}\n{r.stderr[-2000:]}")
                fails += 1
                if fails >= 2:
                    sys.exit("stopping after 2 failed runs; fix the error above and rerun")
                continue
            print(f"       val AUPRC {s['val']['auprc']:.4f}  test AUPRC "
                  f"{s['test_cached_windows']['auprc']:.4f} (best round {s['best_round']})", flush=True)

    lines = ["Severity sweep: FedAvg, corrupted vs clean (control), paired by fold, seed "
             f"{a.seed}. EXPLORATORY (added after Gate 2).",
             f"harm rule (validation): mean drop >= {HARM_DROP} and lower in >= {HARM_FOLDS}/6 folds", "",
             f"{'time':>5}{'k':>3}{'share':>7}{'n':>3}{'val clean':>11}{'val corr':>10}{'drop':>8}{'lower':>7}"
             f"{'test clean':>12}{'test corr':>11}  harm"]
    harmful = []
    for frac, k in sorted(itertools.product(FRACS, KS), key=lambda c: share(*c)):
        rows = []
        for fold in a.folds:
            c = finished(a.control / f"fedavg_f{fold}_s{a.seed}")
            s = finished(a.root / cell_tag(frac, k, fold, a.seed))
            if c and s:
                rows.append((c["val"]["auprc"], s["val"]["auprc"],
                             c["test_cached_windows"]["auprc"], s["test_cached_windows"]["auprc"]))
        if not rows:
            lines.append(f"{frac:>5}{k:>3}{share(frac, k):>7.2f}  0  (no runs yet)")
            continue
        r = np.array(rows)
        drop = r[:, 0] - r[:, 1]
        lower = int((drop > 0).sum())
        harm = len(r) == len(a.folds) == 6 and drop.mean() >= HARM_DROP and lower >= HARM_FOLDS
        if harm:
            harmful.append((frac, k))
        lines.append(f"{frac:>5}{k:>3}{share(frac, k):>7.2f}{len(r):>3}{r[:, 0].mean():>11.4f}{r[:, 1].mean():>10.4f}"
                     f"{drop.mean():>+8.4f}{lower:>5}/{len(r)}{r[:, 2].mean():>12.4f}{r[:, 3].mean():>11.4f}"
                     f"  {'YES' if harm else ('incomplete' if len(r) < 6 else 'no')}")
    lines.append("")
    lines.append(f"-> selected severity (mildest harmful): time {harmful[0][0]}, k {harmful[0][1]}" if harmful
                 else "-> no harmful cell (among complete cells)")
    txt = "\n".join(lines)
    (a.root / "severity_report.txt").write_text(txt)
    print(txt)
    mark_ok()


if __name__ == "__main__":
    main()
