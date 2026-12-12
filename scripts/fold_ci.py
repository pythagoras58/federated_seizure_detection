"""Fold-level 95% confidence intervals for the Gate 2 training comparisons (added 9 Dec 2026 for
the internal review: the 18 fold x seed units share folds, so seeds are averaged per fold and a
t-interval is taken over the 6 fold means).

  QTLA - B6 test AUPRC        from <gate2>/main/{fisher,qtla}_f*_s*/logs/*/summary.json (latest ok run)
  corrupted - clean FedAvg    from <gate2>/control_report.txt (per fold/seed table)

Usage: python scripts/fold_ci.py --gate2 F:\\tfei_data\\gate2   (writes <gate2>/fold_ci_report.txt)
"""
from __future__ import annotations

import argparse
import glob
import json
import re
from pathlib import Path

import numpy as np
from scipy import stats


def latest_ok(gate2: Path, method: str) -> dict:
    out = {}
    for d in glob.glob(str(gate2 / "main" / f"{method}_f*_s*")):
        for s in sorted(glob.glob(d + "/logs/*/summary.json"), reverse=True):
            try:
                if json.loads(Path(s).with_name("run.json").read_text())["status"] != "ok":
                    continue
            except (FileNotFoundError, KeyError, json.JSONDecodeError):
                continue
            j = json.loads(Path(s).read_text())
            out[(j["fold"], j["seed"])] = j["test_cached_windows"]["auprc"]
            break
    return out


def ci(fold_means: np.ndarray):
    m = fold_means.mean()
    h = stats.t.ppf(0.975, len(fold_means) - 1) * fold_means.std(ddof=1) / np.sqrt(len(fold_means))
    return m, m - h, m + h


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gate2", type=Path, required=True)
    a = ap.parse_args()
    f, q = latest_ok(a.gate2, "fisher"), latest_ok(a.gate2, "qtla")
    assert len(f) == len(q) == 18, (len(f), len(q))
    d = np.array([[q[(fo, s)] - f[(fo, s)] for s in range(3)] for fo in range(6)])
    rows = re.findall(r"^\s+(\d)\s+(\d)\s+[\d.]+\s+[\d.]+\s+([\d.]+)\s+([\d.]+)\s*$",
                      (a.gate2 / "control_report.txt").read_text(), re.M)
    assert len(rows) == 18, len(rows)
    c = np.zeros((6, 3))
    for fo, s, clean, art in rows:
        c[int(fo), int(s)] = float(art) - float(clean)
    L = ["Fold-level 95% t-intervals over 6 fold means (seeds averaged per fold)"]
    for name, x in (("QTLA - B6 test AUPRC (Gate 2)", d), ("FedAvg corrupted - clean test AUPRC (control)", c)):
        m, lo, hi = ci(x.mean(1))
        L.append(f"{name}: mean {m:+.4f}, 95% CI [{lo:+.4f}, {hi:+.4f}]")
    txt = "\n".join(L)
    (a.gate2 / "fold_ci_report.txt").write_text(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()
