"""Preprocess CHB-MIT into continuous filtered signals + per-window labels and SQI indicators.

Per EDF file, writes to <out>/<case>/:
  <stem>_sig.npy   float16 [18, T]  0.5-40 Hz zero-phase FIR, 256->128 Hz,
                                   per-recording per-channel robust scaling (median/IQR; label-free)
  <stem>_win.npz   start_s[N]      window start (s), 4 s windows, 1 s hop
                   ictal_frac[N]   fraction of the window inside an annotated seizure
                   sqi[N,18,8]     raw quality indicators (sqi.INDICATORS), from the UNFILTERED 256 Hz signal
and appends a row to <out>/manifest.csv. Only files whose SHA-256 matches PhysioNet's
SHA256SUMS.txt are processed, so the script can run while the download is still going;
re-running skips finished files.

Usage:
  F:\\tfei_env\\Scripts\\python.exe scripts\\preprocess_chbmit.py --raw F:\\tfei_data\\chbmit --out F:\\tfei_data\\processed
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import sys
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from mne.filter import filter_data
from scipy.signal import resample_poly

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tfei.data.chbmit import FileInfo, list_files, load_edf_18  # noqa: E402
from tfei.data.sqi import compute_indicators  # noqa: E402

FS_OUT = 128
WIN_S, HOP_S = 4.0, 1.0
BAND = (0.5, 40.0)
FIELDS = ["case", "patient", "file", "status", "reason", "duration_s", "n_windows", "n_seizures", "ictal_s"]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def window_labels(n_win: int, seizures: list[tuple[int, int]]) -> tuple[np.ndarray, np.ndarray]:
    start = np.arange(n_win, dtype=np.float32) * HOP_S
    frac = np.zeros(n_win, np.float32)
    for s0, s1 in seizures:
        ov = np.clip(np.minimum(start + WIN_S, s1) - np.maximum(start, s0), 0, None)
        frac += ov / WIN_S
    return start, np.clip(frac, 0, 1)


def process(info: FileInfo, raw_root: Path, out_root: Path) -> dict:
    row = dict(case=info.case, patient=info.patient, file=info.name, status="ok", reason="",
               duration_s="", n_windows="", n_seizures=len(info.seizures),
               ictal_s=sum(e - s for s, e in info.seizures))
    loaded = load_edf_18(raw_root / info.case / info.name)
    if isinstance(loaded, str):
        row.update(status="dropped", reason=loaded)
        return row
    raw, fs, pmin, pmax = loaded
    if fs != 256:
        row.update(status="dropped", reason=f"fs={fs}")
        return row

    sqi = compute_indicators(raw, fs, pmin, pmax, WIN_S, HOP_S)

    x = filter_data(raw.astype(np.float64), fs, BAND[0], BAND[1], method="fir",
                    phase="zero", fir_design="firwin", verbose="ERROR")
    x = resample_poly(x, 1, int(fs // FS_OUT), axis=1)
    med = np.median(x, axis=1, keepdims=True)
    iqr = np.subtract(*np.percentile(x, [75, 25], axis=1))[:, None]
    x = (x - med) / np.maximum(iqr, 1e-6)

    n_win = (x.shape[1] - int(WIN_S * FS_OUT)) // int(HOP_S * FS_OUT) + 1
    n_win = min(n_win, sqi.shape[0])
    start, frac = window_labels(n_win, info.seizures)

    dst = out_root / info.case
    dst.mkdir(parents=True, exist_ok=True)
    stem = Path(info.name).stem
    np.save(dst / f"{stem}_sig.npy", x.astype(np.float16))
    np.savez(dst / f"{stem}_win.npz", start_s=start, ictal_frac=frac, sqi=sqi[:n_win].astype(np.float32))
    row.update(duration_s=round(raw.shape[1] / fs, 1), n_windows=n_win)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path,
                    default=Path(r"F:\tfei_data\chbmit-1.0.0\chb-mit-scalp-eeg-database-1.0.0"))
    ap.add_argument("--out", type=Path, default=Path(r"F:\tfei_data\processed"))
    ap.add_argument("--cases", nargs="*", help="e.g. chb01 chb02 (default: all included)")
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()

    a.out.mkdir(parents=True, exist_ok=True)
    manifest = a.out / "manifest.csv"
    done = set()
    if manifest.exists():
        with open(manifest, newline="") as f:
            done = {(r["case"], r["file"]) for r in csv.DictReader(f)}

    sums = {}
    for line in (a.raw / "SHA256SUMS.txt").read_text().splitlines():
        if line.strip():
            h, rel = line.split(maxsplit=1)
            sums[rel.strip()] = h

    todo, waiting = [], 0
    for info in list_files(a.raw):
        if a.cases and info.case not in a.cases:
            continue
        if (info.case, info.name) in done:
            continue
        p = a.raw / info.case / info.name
        if not p.exists() or sha256(p) != sums.get(f"{info.case}/{info.name}"):
            waiting += 1  # not (fully) downloaded yet
            continue
        todo.append(info)
    print(f"to process: {len(todo)}  not yet downloaded/verified: {waiting}  already done: {len(done)}")

    new_file = not manifest.exists()
    with open(manifest, "a", newline="") as f, ProcessPoolExecutor(a.workers) as ex:
        w = csv.DictWriter(f, FIELDS)
        if new_file:
            w.writeheader()
        futs = {ex.submit(process, i, a.raw, a.out): i for i in todo}
        for k, fut in enumerate(as_completed(futs), 1):
            info = futs[fut]
            try:
                row = fut.result()
            except Exception:
                traceback.print_exc()
                continue  # not written to manifest -> retried next run
            w.writerow(row)
            f.flush()
            print(f"[{k}/{len(todo)}] {info.case}/{info.name} {row['status']} {row['reason']}")


if __name__ == "__main__":
    main()
