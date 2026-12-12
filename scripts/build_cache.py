"""Build the training window cache (one file per patient) from the processed signals.

F: is a USB hard disk, so random window reads during training would be slow. This
script reads every recording once, sequentially, and keeps:
  ictal      : every window with ictal_frac >= 0.5 (hop 1 s, overlapping)
  interictal : windows with ictal_frac == 0, every --stride-th window (random offset per
               file, fixed by --seed); each stands for `stride` windows (weight = stride)
Windows with 0 < ictal_frac < 0.5 (seizure edges) are not used for training.

Per patient writes <out>/<patient>.npz:
  x        float16 [N, 18, 512]   4 s at 128 Hz, robust-scaled signal
  y        int8    [N]            1 ictal, 0 interictal
  w        float32 [N]            1 for ictal, stride for interictal (true-prevalence weight)
  sqi      float32 [N, 18, 8]     raw quality indicators of the window
  file_id  int16   [N]            row index into <out>/files.csv
  start_s  float32 [N]            window start within its file (s)
Existing patient files are skipped (resumable); each file is written to a temporary
name and renamed only when complete. Full evaluation on continuous recordings does NOT
use this cache.

Usage:
  F:\\tfei_env\\Scripts\\python.exe scripts\\build_cache.py
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tfei.runlog import mark_ok, start_run  # noqa: E402

FS, WIN = 128, 512


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--processed", type=Path, default=Path(r"F:\tfei_data\processed"))
    ap.add_argument("--out", type=Path, default=Path(r"F:\tfei_data\cache\s15"))
    ap.add_argument("--stride", type=int, default=15)
    ap.add_argument("--seed", type=int, default=2027)
    ap.add_argument("--patients", nargs="*", help="subset, e.g. P01 P02 (default: all)")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    start_run(a.out, "cache", a, inputs=[a.processed / "manifest.csv"])
    rng = np.random.default_rng(a.seed)

    with open(a.processed / "manifest.csv", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["status"] == "ok"]
    rows.sort(key=lambda r: (r["patient"], r["case"], r["file"]))
    files_csv = a.out / "files.csv"
    if not files_csv.exists():
        tmp = files_csv.with_suffix(".tmp")
        with open(tmp, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["file_id", "patient", "case", "file"])
            for i, r in enumerate(rows):
                w.writerow([i, r["patient"], r["case"], r["file"]])
        os.replace(tmp, files_csv)
    by_pt = defaultdict(list)
    for i, r in enumerate(rows):
        by_pt[r["patient"]].append((i, r))
    offsets = {i: int(rng.integers(a.stride)) for i in range(len(rows))}  # fixed per file

    for pt in sorted(by_pt):
        if a.patients and pt not in a.patients:
            continue
        dst = a.out / f"{pt}.npz"
        if dst.exists():
            print(f"{pt}: exists, skipped")
            continue
        parts = defaultdict(list)
        for fid, r in by_pt[pt]:
            stem = Path(r["file"]).stem
            z = np.load(a.processed / r["case"] / f"{stem}_win.npz")
            frac, sqi, start = z["ictal_frac"], z["sqi"], z["start_s"]
            sig = np.load(a.processed / r["case"] / f"{stem}_sig.npy")
            n = min(len(frac), (sig.shape[1] - WIN) // FS + 1)
            pos = np.flatnonzero(frac[:n] >= 0.5)
            neg = np.flatnonzero(frac[:n] == 0)[offsets[fid]::a.stride]
            idx = np.concatenate([pos, neg])
            parts["x"].append(np.stack([sig[:, k * FS:k * FS + WIN] for k in idx]).astype(np.float16)
                              if len(idx) else np.zeros((0, sig.shape[0], WIN), np.float16))
            parts["y"].append(np.r_[np.ones(len(pos), np.int8), np.zeros(len(neg), np.int8)])
            parts["w"].append(np.r_[np.ones(len(pos), np.float32), np.full(len(neg), a.stride, np.float32)])
            parts["sqi"].append(sqi[idx].astype(np.float32))
            parts["file_id"].append(np.full(len(idx), fid, np.int16))
            parts["start_s"].append(start[idx].astype(np.float32))
        out = {k: np.concatenate(v) for k, v in parts.items()}
        tmp = dst.with_name(dst.stem + "_tmp.npz")
        np.savez(tmp, **out)
        os.replace(tmp, dst)
        print(f"{pt}: {int(out['y'].sum())} ictal + {int((out['y'] == 0).sum())} interictal windows "
              f"({out['x'].nbytes / 1e9:.2f} GB)")
    mark_ok()


if __name__ == "__main__":
    main()
