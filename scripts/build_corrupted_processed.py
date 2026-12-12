"""Artifact-corrupted copy of the PROCESSED continuous recordings, for test-time robustness
(Gate 3). Same format as scripts/preprocess_chbmit.py output, so inference code treats a
clean and a corrupted folder identically:
  <out>/<case>/<stem>_sig.npy   float16 [18, T]  robust-scaled 128 Hz signal (of the corrupted raw)
  <out>/<case>/<stem>_win.npz   start_s, ictal_frac (copied from clean), sqi (corrupted),
                                art_frac (fraction of each 4 s window inside an artifact episode)
  <out>/manifest.csv            copy of the clean manifest

Pipeline per recording = scripts/build_artifact_cache.py (raw EDF -> inject artifacts in uV
-> quality indicators -> transform), but on the whole recording. The artifact seed differs
from the training caches (default 4242), so test-time artifacts are new draws.
Resumable (finished recordings skipped); every file written to a temp name then renamed.

Usage (server):
  python scripts/build_corrupted_processed.py --raw <raw> --processed <processed> \
      --out <data>/processed_art30 --time-frac 0.3 --workers 16
"""
from __future__ import annotations

import argparse
import csv
import os
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_artifact_cache import FS_OUT, HOP_S, WIN_S, transform  # noqa: E402
from tfei.data.artifacts import ArtifactConfig, inject  # noqa: E402
from tfei.data.artifacts_heldout import HeldoutConfig, inject_heldout  # noqa: E402
from tfei.data.chbmit import load_edf_18  # noqa: E402
from tfei.data.sqi import compute_indicators  # noqa: E402
from tfei.runlog import mark_ok, start_run  # noqa: E402


def corrupt(raw, fs, seed, fid, frac, family="standard"):
    """Deterministic: the same (seed, fid, frac, family) and recording give the same artifacts."""
    rng = np.random.default_rng([seed, fid])
    if family == "heldout":
        return inject_heldout(raw, fs, rng, HeldoutConfig(time_frac=frac))
    return inject(raw, fs, rng, ArtifactConfig(time_frac=frac))


def job_ids(processed: Path, max_files: int = 0) -> dict:
    """file name -> fid exactly as main() numbers recordings (all ok rows, sorted; max_files as in main)."""
    with open(Path(processed) / "manifest.csv", newline="") as f:
        rows = sorted((r for r in csv.DictReader(f) if r["status"] == "ok"), key=lambda r: (r["patient"], r["file"]))
    if max_files:                                 # smoke test only
        seen = {}
        rows = [r for r in rows if seen.setdefault(r["patient"], []).append(1) or len(seen[r["patient"]]) <= max_files]
    return {r["file"]: (i, r["case"]) for i, r in enumerate(rows)}


def process(job):
    raw_root, processed, out, case, fname, fid, seed, frac, family = job
    stem = Path(fname).stem
    dst_sig, dst_win = Path(out) / case / f"{stem}_sig.npy", Path(out) / case / f"{stem}_win.npz"
    if dst_sig.exists() and dst_win.exists():
        return fname, "skipped", 0.0
    loaded = load_edf_18(Path(raw_root) / case / fname)
    if isinstance(loaded, str):
        raise RuntimeError(f"{case}/{fname}: {loaded}")
    raw, fs, pmin, pmax = loaded
    raw2, tmap = corrupt(raw, fs, seed, fid, frac, family)
    sqi = compute_indicators(raw2, fs, pmin, pmax, WIN_S, HOP_S)
    sig = transform(raw2, fs)
    clean = np.load(Path(processed) / case / f"{stem}_win.npz")
    start = clean["start_s"]
    n = len(start)
    w_raw = int(WIN_S * fs)
    af = np.array([(tmap[int(s * fs):int(s * fs) + w_raw] >= 0).mean() for s in start], np.float32)
    dst_sig.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst_sig.with_name(dst_sig.stem + "_tmp.npy")
    with open(tmp, "wb") as f:
        np.save(f, sig)
    os.replace(tmp, dst_sig)
    tmp = dst_win.with_name(dst_win.stem + "_tmp.npz")
    with open(tmp, "wb") as f:
        np.savez(f, start_s=start, ictal_frac=clean["ictal_frac"], sqi=sqi[:n].astype(np.float32), art_frac=af)
    os.replace(tmp, dst_win)
    return fname, "ok", float((af > 0).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, default=Path(r"F:\tfei_data\chbmit-1.0.0\chb-mit-scalp-eeg-database-1.0.0"))
    ap.add_argument("--processed", type=Path, default=Path(r"F:\tfei_data\processed"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--time-frac", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=4242)
    ap.add_argument("--family", choices=["standard", "heldout"], default="standard",
                    help="heldout = artifacts_heldout.py types (review 9 Dec 2026); use a different --seed")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--patients", nargs="*", help="subset, e.g. P01 P05 (default: all)")
    ap.add_argument("--max-files", type=int, default=0, help="smoke test only: recordings per patient")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    start_run(a.out, "corrupted_processed", a, inputs=[a.processed / "manifest.csv"])
    with open(a.processed / "manifest.csv", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["status"] == "ok"]
    if not (a.out / "manifest.csv").exists():
        shutil.copyfile(a.processed / "manifest.csv", a.out / "manifest.csv")
    rows.sort(key=lambda r: (r["patient"], r["file"]))
    if a.max_files:                               # smoke test only
        seen = {}
        rows = [r for r in rows if seen.setdefault(r["patient"], []).append(1) or len(seen[r["patient"]]) <= a.max_files]
    jobs = [(str(a.raw), str(a.processed), str(a.out), r["case"], r["file"], i, a.seed, a.time_frac, a.family)
            for i, r in enumerate(rows) if not a.patients or r["patient"] in a.patients]
    print(f"{len(jobs)} recordings, family {a.family}, time_frac {a.time_frac}, seed {a.seed}")
    done = 0
    with ProcessPoolExecutor(a.workers) as ex:
        for fname, status, touched in ex.map(process, jobs):
            done += 1
            if status == "ok":
                print(f"[{done}/{len(jobs)}] {fname}: {100 * touched:.0f}% windows touched", flush=True)
    mark_ok()


if __name__ == "__main__":
    main()
