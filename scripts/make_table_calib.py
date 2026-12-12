"""Table: window-level calibration (ECE, Brier) on test patients, parsed from gate3_report.txt.
Writes results/gate3/table_calib.tex (single column). No number is retyped.

Usage: python scripts/make_table_calib.py --dir results/gate3
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

METHODS = [("fedavg", "FedAvg"), ("fisher", "B6"), ("qtla", "QTLA")]
ESTS = [("MAP", "Plain"), ("TS", "Temp.\\ scaling"), ("Laplace", "Laplace"), ("Ensemble", "Ensemble (3)")]
CONDS = ["clean", "art30", "art160"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", type=Path, default=Path("results/gate3"))
    a = ap.parse_args()
    txt = (a.dir / "gate3_report.txt").read_text()
    v = {}
    for m in re.finditer(r"^(fedavg|fisher|qtla)\s+(clean|art30|art160)\s+(MAP|TS|Laplace|Ensemble)\s+([\d.]+)\s+([\d.]+)$",
                         txt, re.M):
        v[(m[1], m[2], m[3])] = (float(m[4]), float(m[5]))
    assert len(v) == 33, len(v)
    best = {c: min(b for (_, cc, _), (_, b) in v.items() if cc == c) for c in CONDS}
    tex = [r"\begin{table}[t]", r"\centering",
           r"\caption{Window-level calibration on labelled test windows (true prevalence): ECE (15 bins) / Brier score. "
           r"Laplace is available only for the precision-weighted rules.}",
           r"\label{tab:calib}", r"\setlength{\tabcolsep}{3pt}", r"\begin{tabular}{llccc}", r"\toprule",
           r"Model & Estimator & Clean & $\sim$26\% & $\sim$80\% \\", r"\midrule"]
    for mi, (m, ml) in enumerate(METHODS):
        rows = [(e, el) for e, el in ESTS if (m, "clean", e) in v]
        for ri, (e, el) in enumerate(rows):
            cells = []
            for c in CONDS:
                ece, br = v[(m, c, e)]
                b = f"{br:.4f}"
                if br == best[c]:
                    b = rf"\textbf{{{b}}}"
                cells.append(f"{ece:.3f} / {b}")
            tex.append(f"{ml if ri == 0 else ''} & {el} & " + " & ".join(cells) + r" \\")
        tex.append(r"\midrule" if mi < len(METHODS) - 1 else r"\bottomrule")
    tex += [r"\end{tabular}", r"\end{table}"]
    (a.dir / "table_calib.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")
    print("\n".join(tex))


if __name__ == "__main__":
    main()
