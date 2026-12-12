"""Build an artifact-corrupted copy of the training window cache (quality-skew clients).

For every recording: load the RAW EDF, inject synthetic artifacts (src/tfei/data/artifacts.py)
in microvolts, then run the SAME pipeline as scripts/preprocess_chbmit.py (quality
indicators on the unfiltered signal; 0.5-40 Hz zero-phase FIR, 256->128 Hz, per-recording
median/IQR scaling of the corrupted recording) and extract EXACTLY the windows of the
clean cache (same file_id / start_s, row for row). Labels and weights are copied.

Per patient writes <out>/<patient>.npz with x, sqi (corrupted), y, w, file_id, start_s and
  art_frac  float32 [N]  fraction of the window covered by an artifact episode
  art_type  int8    [N]  dominant artifact type (artifacts.TYPES index), -1 = clean
Every patient is corrupted once; a fold's quality-skew clients load these files in place
of the clean ones. Resumable (finished patients skipped), written via temp file + rename.

The transform below MUST match scripts/preprocess_chbmit.py; `--check` re-creates one
patient with zero artifacts and verifies it equals the clean cache bit-for-bit.

Usage:
  F:\\tfei_env\\Scripts\\python.exe scripts\\build_artifact_cache.py --workers 4
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from mne.filter import filter_data
from scipy.signal import resample_poly

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tfei.data.artifacts import ArtifactConfig, inject  # noqa: E402
from tfei.data.chbmit import load_edf_18  # noqa: E402
from tfei.data.sqi import compute_indicators  # noqa: E402
from tfei.runlog import mark_ok, start_run  # noqa: E402

FS_OUT, WIN_S, HOP_S, BAND = 128, 4.0, 1.0, (0.5, 40.0)   # = preprocess_chbmit.py
WIN = int(WIN_S * FS_OUT)


def transform(raw: np.ndarray, fs: float) -> np.ndarray:
    x = filter_data(raw.astype(np.float64), fs, BAND[0], BAND[1], method="fir",
                    phase="zero", fir_design="firwin", verbose="ERROR")
    x = resample_poly(x, 1, int(fs // FS_OUT), axis=1)
    med = np.median(x, axis=1, keepdims=True)
    iqr = np.subtract(*np.percentile(x, [75, 25], axis=1))[:, None]
    return ((x - med) / np.maximum(iqr, 1e-6)).astype(np.float16)


def process_file(job):
    raw_root, case, fname, fid, starts, seed, cfg = job
    loaded = load_edf_18(Path(raw_root) / case / fname)
    if isinstance(loaded, str):
        raise RuntimeError(f"{case}/{fname}: {loaded}")
    raw, fs, pmin, pmax = loaded
    rng = np.random.default_rng([seed, fid])
    raw2, tmap = inject(raw, fs, rng, ArtifactConfig(**cfg))
    sqi = compute_indicators(raw2, fs, pmin, pmax, WIN_S, HOP_S)
    sig = transform(raw2, fs)
    k = starts.astype(np.int64)
    x = np.stack([sig[:, s * FS_OUT:s * FS_OUT + WIN] for s in k]) if len(k) else np.zeros((0, 18, WIN), np.float16)
    w_raw = int(WIN_S * fs)
    frac = np.empty(len(k), np.float32)
    typ = np.empty(len(k), np.int8)
    for j, s in enumerate(k):
        seg = tmap[int(s * fs):int(s * fs) + w_raw]
        frac[j] = (seg >= 0).mean()
        typ[j] = np.bincount(seg[seg >= 0]).argmax() if frac[j] > 0 else -1
    return fid, x, sqi[k].astype(np.float32), frac, typ


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, default=Path(r"F:\tfei_data\chbmit-1.0.0\chb-mit-scalp-eeg-database-1.0.0"))
    ap.add_argument("--clean", type=Path, default=Path(r"F:\tfei_data\cache\s15"))
    ap.add_argument("--out", type=Path, default=Path(r"F:\tfei_data\cache\s15_art30"))
    ap.add_argument("--time-frac", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=2027)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--patients", nargs="*")
    ap.add_argument("--check", action="store_true", help="zero artifacts on the first patient; must equal clean cache")
    a = ap.parse_args()
    cfg = ArtifactConfig(time_frac=0.0 if a.check else a.time_frac).to_dict()
    a.out.mkdir(parents=True, exist_ok=True)
    start_run(a.out, "artifact_cache", a, inputs=[a.clean / "files.csv"])
    print("artifact config:", json.dumps(cfg))

    with open(a.clean / "files.csv", newline="") as f:
        files = {int(r["file_id"]): r for r in csv.DictReader(f)}
    pts = sorted({r["patient"] for r in files.values()})
    if a.patients:
        pts = [p for p in pts if p in a.patients]
    if a.check:
        pts = pts[:1]

    with ProcessPoolExecutor(a.workers) as ex:
        for pt in pts:
            dst = a.out / f"{pt}.npz"
            if dst.exists() and not a.check:
                print(f"{pt}: exists, skipped")
                continue
            clean = dict(np.load(a.clean / f"{pt}.npz"))
            rows = defaultdict(list)
            for i, fid in enumerate(clean["file_id"]):
                rows[int(fid)].append(i)
            if a.check:  # 3 recordings (one with seizures) are enough to prove equality
                ict = [f for f, idx in rows.items() if clean["y"][idx].any()][:1]
                keep = ict + [f for f in rows if f not in ict][:2]
                rows = {f: rows[f] for f in keep}
            jobs = [(str(a.raw), files[fid]["case"], files[fid]["file"], fid,
                     clean["start_s"][idx], a.seed, cfg) for fid, idx in rows.items()]
            res = {r[0]: r[1:] for r in ex.map(process_file, jobs)}
            N = len(clean["y"])
            x = np.empty_like(clean["x"])
            sqi = np.empty_like(clean["sqi"])
            frac = np.empty(N, np.float32)
            typ = np.empty(N, np.int8)
            for fid, idx in rows.items():
                x[idx], sqi[idx], frac[idx], typ[idx] = res[fid]
            if a.check:
                sel = np.concatenate([np.asarray(i) for i in rows.values()])
                same_x = np.array_equal(x[sel], clean["x"][sel])
                same_q = np.allclose(sqi[sel], clean["sqi"][sel], rtol=1e-5, atol=1e-6)
                print(f"CHECK {pt}: x identical={same_x}  sqi identical={same_q}")
                if not (same_x and same_q):
                    raise SystemExit("transform does not match preprocessing")
                continue
            tmp = dst.with_name(dst.stem + "_tmp.npz")
            np.savez(tmp, x=x, sqi=sqi, y=clean["y"], w=clean["w"], file_id=clean["file_id"],
                     start_s=clean["start_s"], art_frac=frac, art_type=typ)
            os.replace(tmp, dst)
            print(f"{pt}: {N} windows, {100 * (frac > 0).mean():.1f}% touched by artifacts")
    mark_ok()


if __name__ == "__main__":
    main()
