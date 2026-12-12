"""Continuous-recording inference for trained federated runs (input to Gate 3).

For every finished run of --methods under <gate-root>/main/ and every condition folder
(processed-format: clean = the preprocessing output, corrupted = build_corrupted_processed.py),
the run's global model scores EVERY 4 s window (1 s hop) of every recording of the fold's
validation and test patients. Per window it stores:
  logit     MAP logit (best global model)
  lap_mean  Laplace predictive mean, lap_std its SD: --lap-samples weight draws from
            N(theta_MAP, diag(1/precision)) using the aggregation precision (precision.pt;
            fisher/qtla runs only, else NaN). BatchNorm buffers are kept at MAP.
  q         window quality (the run's own quality model, fitted on validation patients)
  valid     all samples finite (False only inside the flat part of chb17b_69)
  y         1 ictal_frac >= 0.5, 0 ictal_frac == 0, -1 seizure edge (excluded from window metrics)
  art_frac  corrupted conditions only

Output: <out>/<condition>/<run tag>/<patient>.npz  (+ files.json: recordings, durations,
seizure times from the CHB-MIT summaries). Finished (run, condition) pairs are skipped.

Usage (server):
  python scripts/infer_continuous.py --gate-root <data>/gate2 --methods fisher fedavg qtla \
     --cond clean=<data>/processed --cond art30=<data>/processed_art30 \
     --raw <raw> --splits <data>/splits/splits.json --out <data>/continuous
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tfei.data.chbmit import list_files  # noqa: E402
from tfei.data.quality import QualityModel  # noqa: E402
from tfei.data.sqi import INDICATORS  # noqa: E402
from tfei.data.windows import CLIP  # noqa: E402
from tfei.models.backbones import build  # noqa: E402
from tfei.runlog import mark_ok, start_run  # noqa: E402

FS, WIN, HOP = 128, 512, 128


def finished_runs(gate_root: Path, methods):
    for tag_dir in sorted((gate_root / "main").iterdir()):
        if tag_dir.name.split("_")[0] not in methods:
            continue
        for d in sorted((tag_dir / "logs").glob("*_fl_*"), reverse=True):
            try:
                if json.loads((d / "run.json").read_text())["status"] == "ok":
                    yield tag_dir.name, d
                    break
            except (FileNotFoundError, KeyError, json.JSONDecodeError):
                continue


def load_qm(path: Path) -> QualityModel:
    d = json.loads(path.read_text())
    qm = QualityModel()
    qm.a = np.array([d[n]["a"] for n in INDICATORS])
    qm.b = np.array([d[n]["b"] for n in INDICATORS])
    return qm


@torch.no_grad()
def logits_of(models, x: np.ndarray, device, batch=2048) -> np.ndarray:
    """x float16 [n, 18, 512] -> logits [len(models), n]"""
    out = np.empty((len(models), len(x)), np.float32)
    for s in range(0, len(x), batch):
        xb = torch.from_numpy(np.nan_to_num(x[s:s + batch].astype(np.float32), nan=0.0,
                                            posinf=CLIP, neginf=-CLIP)).to(device).clamp_(-CLIP, CLIP)
        for i, m in enumerate(models):
            out[i, s:s + batch] = m(xb).float().cpu().numpy().ravel()
    return out


def laplace_models(state, prec, backbone, n, seed, device):
    g = torch.Generator().manual_seed(seed)
    ms = []
    for _ in range(n):
        st = {k: v.clone() for k, v in state.items()}
        for k, p in prec.items():
            st[k] = st[k] + torch.randn(st[k].shape, generator=g) / p.clamp_min(1e-12).sqrt()
        m = build(backbone).to(device)
        m.load_state_dict(st)
        ms.append(m.eval())
    return ms


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gate-root", type=Path, required=True)
    ap.add_argument("--methods", nargs="*", default=["fisher", "fedavg", "qtla"])
    ap.add_argument("--cond", action="append", required=True, help="label=processed_dir")
    ap.add_argument("--raw", type=Path, required=True, help="CHB-MIT root (seizure times from the summaries)")
    ap.add_argument("--splits", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--lap-samples", type=int, default=10)
    ap.add_argument("--folds", nargs="*", type=int)
    ap.add_argument("--max-files", type=int, default=0, help="smoke test only: recordings per patient")
    a = ap.parse_args()
    conds = dict(c.split("=", 1) for c in a.cond)
    for lab, p in conds.items():
        if not (Path(p) / "manifest.csv").exists():
            sys.exit(f"missing {p}/manifest.csv (condition {lab}); nothing run")
    a.out.mkdir(parents=True, exist_ok=True)
    start_run(a.out, "infer_continuous", a, inputs=[a.splits])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seizures = {fi.name: fi.seizures for fi in list_files(a.raw)}
    folds = json.loads(a.splits.read_text())["folds"]
    with open(Path(next(iter(conds.values()))) / "manifest.csv", newline="") as f:
        by_pt = {}
        for r in csv.DictReader(f):
            if r["status"] == "ok":
                by_pt.setdefault(r["patient"], []).append(r)
    for v in by_pt.values():
        v.sort(key=lambda r: r["file"])

    runs = list(finished_runs(a.gate_root, set(a.methods)))
    print(f"{len(runs)} finished runs, conditions {list(conds)}, device {device}")
    for tag, rd in runs:
        summ = json.loads((rd / "summary.json").read_text())
        if a.folds is not None and summ["fold"] not in a.folds:
            continue
        fold = folds[summ["fold"]]
        pts = fold["val"] + fold["test"]
        todo = [lab for lab in conds if not (a.out / lab / tag / "done.json").exists()]
        if not todo:
            print(f"[skip] {tag}")
            continue
        backbone = summ["recipe"]["backbone"]
        state = torch.load(rd / "best_global.pt", map_location="cpu")
        mp = build(backbone).to(device)
        mp.load_state_dict(state)
        models = [mp.eval()]
        has_lap = (rd / "precision.pt").exists() and a.lap_samples > 0
        if has_lap:
            models += laplace_models(state, torch.load(rd / "precision.pt", map_location="cpu"),
                                     backbone, a.lap_samples, 1000 + summ["seed"], device)
        qm = load_qm(rd / "quality_model.json")
        for lab in todo:
            od = a.out / lab / tag
            od.mkdir(parents=True, exist_ok=True)
            meta = {}
            for pt in pts:
                recs = by_pt[pt][:a.max_files] if a.max_files else by_pt[pt]
                cols = {k: [] for k in ("logit", "lap_mean", "lap_std", "q", "valid", "y", "start_s", "file_idx", "art_frac")}
                meta[pt] = []
                for j, r in enumerate(recs):
                    stem = Path(r["file"]).stem
                    base = Path(conds[lab]) / r["case"]
                    z = np.load(base / f"{stem}_win.npz")
                    sig = np.load(base / f"{stem}_sig.npy")
                    n = min(len(z["start_s"]), (sig.shape[1] - WIN) // HOP + 1)
                    x = np.lib.stride_tricks.sliding_window_view(sig, WIN, axis=1)[:, ::HOP][:, :n].transpose(1, 0, 2)
                    valid = np.isfinite(x).all(axis=(1, 2))
                    lg = logits_of(models, x, device)
                    pr = 1 / (1 + np.exp(-lg[1:])) if has_lap else None
                    fr = z["ictal_frac"][:n]
                    cols["logit"].append(lg[0])
                    cols["lap_mean"].append(pr.mean(0) if has_lap else np.full(n, np.nan, np.float32))
                    cols["lap_std"].append(pr.std(0) if has_lap else np.full(n, np.nan, np.float32))
                    cols["q"].append(qm.q(z["sqi"][:n])[0])
                    cols["valid"].append(valid)
                    cols["y"].append(np.where(fr >= 0.5, 1, np.where(fr == 0, 0, -1)).astype(np.int8))
                    cols["start_s"].append(z["start_s"][:n].astype(np.float32))
                    cols["file_idx"].append(np.full(n, j, np.int16))
                    cols["art_frac"].append(z["art_frac"][:n] if "art_frac" in z.files else np.zeros(n, np.float32))
                    meta[pt].append(dict(file=r["file"], n=int(n), duration_s=float(r["duration_s"]),
                                         seizures=seizures.get(r["file"], [])))
                arr = {k: np.concatenate(v) for k, v in cols.items()}
                tmp = od / f"{pt}_tmp.npz"
                with open(tmp, "wb") as f:
                    np.savez(f, **arr)
                os.replace(tmp, od / f"{pt}.npz")
                print(f"  {lab} {tag} {pt}: {len(arr['y'])} windows, {int((~arr['valid']).sum())} invalid", flush=True)
            (od / "files.json").write_text(json.dumps(meta))
            (od / "done.json").write_text(json.dumps(dict(run_dir=str(rd), fold=summ["fold"], seed=summ["seed"],
                                                          method=summ["method"], val=fold["val"], test=fold["test"],
                                                          laplace=has_lap, lap_samples=a.lap_samples)))
        print(f"[done] {tag}", flush=True)
    mark_ok()


if __name__ == "__main__":
    main()
