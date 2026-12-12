"""Gate 1 / Hyp-A1: is the signal-quality score confounded with seizures?

For each fold of splits.json: fit the quality model on the fold's training+validation
patients (label-free), score the fold's TEST patients, and measure
    AUROC(1 - q  ->  ictal vs interictal)
0.5 = no confound. Gate passes if the pooled AUROC <= 0.6 (docs/02 Hyp-A1); values well
below 0.5 mean seizures look *cleaner* than background (less harmful, still reported).

Windows: ictal = fully inside a seizure (ictal_frac == 1); interictal = no overlap
(ictal_frac == 0), subsampled every --stride windows (stride 4 = non-overlapping);
transition windows are excluded.

Also reports the same AUROC for every single indicator and for indicator subsets
(dropping amplitude / kurtosis / EMG), so a failing indicator can be identified.

Outputs (into <out>/logs/<timestamp>_gate1/, next to run.json and run.log) gate1_report.txt, gate1_folds.csv, gate1_per_patient.csv, quality_fold*.json

Usage:
  F:\\tfei_env\\Scripts\\python.exe scripts\\gate1_sqi.py
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tfei.data.quality import QUALITY_INDICATORS, QualityModel  # noqa: E402
from tfei.data.sqi import INDICATORS  # noqa: E402
from tfei.runlog import mark_ok, start_run  # noqa: E402

VARIANTS = {
    "final": QUALITY_INDICATORS,  # the score used downstream; the gate applies to this one
    "all": INDICATORS,
    "no_rms": [n for n in INDICATORS if n != "rms_z"],
    "no_kurt": [n for n in INDICATORS if n != "kurt"],
    "no_rms_kurt": [n for n in INDICATORS if n not in ("rms_z", "kurt")],
    "no_rms_kurt_hf": [n for n in INDICATORS if n not in ("rms_z", "kurt", "hf_ratio")],
}
GATE = 0.6


def load_patients(processed: Path, stride: int) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """-> patient -> (sqi[N, 18, 8], y[N]) with y=1 ictal, 0 interictal."""
    acc = defaultdict(lambda: ([], []))
    with open(processed / "manifest.csv", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["status"] == "ok"]
    for i, r in enumerate(rows, 1):
        z = np.load(processed / r["case"] / (Path(r["file"]).stem + "_win.npz"))
        fr, sqi = z["ictal_frac"], z["sqi"]
        inter = np.flatnonzero(fr == 0)[::stride]
        ict = np.flatnonzero(fr >= 1.0)
        sel = np.concatenate([inter, ict])
        acc[r["patient"]][0].append(sqi[sel])
        acc[r["patient"]][1].append(np.r_[np.zeros(len(inter), np.int8), np.ones(len(ict), np.int8)])
        if i % 100 == 0:
            print(f"  loaded {i}/{len(rows)} files")
    return {p: (np.concatenate(s), np.concatenate(y)) for p, (s, y) in acc.items()}


def auroc(y, score):
    return float(roc_auc_score(y, score)) if 0 < y.sum() < len(y) else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--processed", type=Path, default=Path(r"F:\tfei_data\processed"))
    ap.add_argument("--splits", type=Path, default=Path(r"F:\tfei_data\splits\splits.json"))
    ap.add_argument("--out", type=Path, default=Path(r"F:\tfei_data\gate1"))
    ap.add_argument("--stride", type=int, default=4)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    out = start_run(a.out, "gate1", a, inputs=[a.processed / "manifest.csv", a.splits])
    # every output goes into this run's own folder: earlier results are never overwritten

    folds = json.loads(a.splits.read_text())["folds"]
    print("loading windows ...")
    data = load_patients(a.processed, a.stride)
    n_ict = sum(int(y.sum()) for _, y in data.values())
    print(f"patients {len(data)}  ictal windows {n_ict}  interictal windows "
          f"{sum(len(y) for _, y in data.values()) - n_ict}")

    pooled = defaultdict(lambda: ([], []))      # key -> (y list, score list) over all test patients
    fold_rows, pat_rows = [], []
    for fd in folds:
        k = fd["fold"]
        fit_pts = [p for p in fd["train"] + fd["val"] if p in data]
        qm = QualityModel().fit(np.concatenate([data[p][0] for p in fit_pts]))
        (out / f"quality_fold{k}.json").write_text(json.dumps(qm.to_dict(), indent=1))

        test = [p for p in fd["test"] if p in data]
        S = np.concatenate([data[p][0] for p in test])
        y = np.concatenate([data[p][1] for p in test])
        pid = np.concatenate([[p] * len(data[p][1]) for p in test])
        scores = {f"q:{v}": 1 - qm.q(S, use)[0] for v, use in VARIANTS.items()}
        g = qm.g(S).mean(1)  # channel-mean soft score per indicator
        scores.update({f"g:{n}": 1 - g[:, j] for j, n in enumerate(INDICATORS)})

        row = dict(fold=k, test="+".join(test), n_ictal=int(y.sum()), n_inter=int(len(y) - y.sum()))
        for key, sc in scores.items():
            row[key] = round(auroc(y, sc), 3)
            pooled[key][0].append(y)
            pooled[key][1].append(sc)
        fold_rows.append(row)
        q_all = 1 - scores["q:final"]
        for p in test:
            m = pid == p
            pat_rows.append(dict(fold=k, patient=p, n_ictal=int(y[m].sum()),
                                 q_ictal=round(float(q_all[m][y[m] == 1].mean()), 3) if y[m].sum() else "",
                                 q_inter=round(float(q_all[m][y[m] == 0].mean()), 3),
                                 **{key: round(auroc(y[m], sc[m]), 3) for key, sc in scores.items()
                                    if key.startswith("q:")}))
        print(f"fold {k} {test}: AUROC q:final={row['q:final']}  q:all={row['q:all']}")

    for name, rows in (("gate1_folds.csv", fold_rows), ("gate1_per_patient.csv", pat_rows)):
        with open(out / name, "w", newline="") as f:
            w = csv.DictWriter(f, list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    lines = [f"Gate 1 (Hyp-A1): AUROC of (1 - q) for ictal vs interictal on held-out test patients",
             f"gate on q:final: pass if pooled AUROC <= {GATE}; 0.5 = no confound; stride={a.stride}", ""]
    lines.append(f"{'score':<22}{'pooled':>8}{'fold mean':>11}{'fold min':>10}{'fold max':>10}"
                 f"{'pt median':>11}")
    for key in pooled:
        yy, ss = np.concatenate(pooled[key][0]), np.concatenate(pooled[key][1])
        fa = np.array([r[key] for r in fold_rows], float)
        pa = np.array([r[key] for r in pat_rows if key in r and r[key] == r[key]], float)
        flag = ""
        if key == "q:final":
            flag = "  PASS" if auroc(yy, ss) <= GATE else "  FAIL"
        lines.append(f"{key:<22}{auroc(yy, ss):>8.3f}{np.nanmean(fa):>11.3f}{np.nanmin(fa):>10.3f}"
                     f"{np.nanmax(fa):>10.3f}{(np.nanmedian(pa) if len(pa) else float('nan')):>11.3f}{flag}")
    lines += ["", f"q:final uses {QUALITY_INDICATORS}", "q:<variant> = full quality score with that indicator set;",
              "g:<indicator> = that indicator's soft score alone (diagnostic).",
              "Per-patient details: gate1_per_patient.csv"]
    txt = "\n".join(lines)
    (out / "gate1_report.txt").write_text(txt)
    print("\n" + txt)
    mark_ok()


if __name__ == "__main__":
    main()
