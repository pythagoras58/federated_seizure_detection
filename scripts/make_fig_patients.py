"""Per-patient false alarms per 24 h, no gating vs quality gating (B6, ~26% corrupted test data),
parsed from the 'Per-patient FA/24h (fisher, art30)' line of gate3_report.txt (no number retyped).

Usage: python scripts/make_fig_patients.py --dir results/gate3
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

NONE_C, Q_C = "#f47230", "#257de0"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", type=Path, default=Path("results/gate3"))
    a = ap.parse_args()
    txt = (a.dir / "gate3_report.txt").read_text()
    line = re.search(r"^Per-patient FA/24h \(fisher, art30\): (.*)$", txt, re.M)[1]
    pts = [(m[1], float(m[2]), float(m[3])) for m in re.finditer(r"(P\d+) ([\d.]+)->([\d.]+)", line)]
    assert len(pts) == 22, len(pts)
    pts.sort(key=lambda p: p[1])
    x = range(len(pts))
    plt.rcParams.update({"font.size": 7, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(3.45, 1.9))
    for i, (_, n, q) in zip(x, pts):
        ax.plot([i, i], [n, q], color="#9a9a9a", lw=0.8, zorder=1)
    ax.scatter(x, [p[1] for p in pts], s=14, color=NONE_C, label="No gating", zorder=2,
               edgecolors="white", linewidths=0.5)
    ax.scatter(x, [p[2] for p in pts], s=14, color=Q_C, label="Quality gating", zorder=3,
               edgecolors="white", linewidths=0.5)
    ax.set_yscale("symlog", linthresh=1.0)
    ax.set_yticks([0, 1, 10, 100])
    ax.set_yticklabels(["0", "1", "10", "100"])
    ax.set_xticks(list(x))
    ax.set_xticklabels([p[0] for p in pts], rotation=90, fontsize=5.5)
    ax.set_ylabel("False alarms per 24 h")
    ax.grid(axis="y", color="#e6e6e6", lw=0.5)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper left", ncol=2, handletextpad=0.2, columnspacing=0.8)
    fig.tight_layout(pad=0.2)
    for ext in ("pdf", "png"):
        fig.savefig(a.dir / f"fig_patients_art30.{ext}", dpi=300)
    print("wrote", a.dir / "fig_patients_art30.pdf")


if __name__ == "__main__":
    main()
