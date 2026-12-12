"""Figure: false alarms per 24 h vs event sensitivity, without and with quality gating,
for clean, ~26% and ~80% corrupted test recordings (B6 models, 22 test patients).

Curves: one common threshold swept 0.05..0.95 over all 18 runs (gate3_sweep.csv); pooled
sensitivity, FA/24h averaged over patients. The Gate 3 operating points (per-run validation
thresholds) and the controls go in a table, not on this figure: averaging runs with
different thresholds places them off these common-threshold curves.

Usage: python scripts/make_fig_gate3.py --dir results/gate3
"""
from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

NONE_C, GATE_C, INK, MUTED, GRID = "#f47230", "#257de0", "#1f1f1f", "#6b6b6b", "#e6e6e6"
PANELS = [("clean", "Clean recordings"), ("art30", "~26% of time corrupted"), ("art160", "~80% of time corrupted")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", type=Path, default=Path("results/gate3"))
    a = ap.parse_args()
    curves = {}
    with open(a.dir / "gate3_sweep.csv", newline="") as f:
        for r in csv.DictReader(f):
            curves.setdefault((r["cond"], r["arm"]), []).append((float(r["sens"]), float(r["fa24_mean"])))
    ops = {}
    for line in (a.dir / "gate3_controls_report.txt").read_text().splitlines():
        m = re.match(r"(clean|art30|art160)\s+(none|q|thr_matched|shuffled)\s+([\d.]+)\s+([\d.]+)", line)
        if m:
            ops[(m[1], m[2])] = (float(m[3]), float(m[4]))

    plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans", "axes.edgecolor": MUTED,
                         "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED})
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.45), sharey=True)
    for ax, (cond, title) in zip(axes, PANELS):
        for arm, col, ls, lab in (("none", NONE_C, (0, (4, 2)), "No gating"), ("q", GATE_C, "-", "Quality gating")):
            pts = sorted(curves[(cond, arm)])
            ax.plot([p[0] for p in pts], [p[1] for p in pts], color=col, lw=2, ls=ls, label=lab, zorder=2)
        ax.set_yscale("log")
        ax.set_ylim(2.5, 260)
        ax.set_xlim(0.22, 0.88)
        ax.set_title(title, fontsize=8, color=INK, pad=4)
        ax.set_xlabel("Event sensitivity")
        ax.grid(True, which="major", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.set_yticks([3, 10, 30, 100])
        ax.set_yticklabels(["3", "10", "30", "100"])
    axes[0].set_ylabel("False alarms per 24 h (log)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, frameon=False, fontsize=7.5, bbox_to_anchor=(0.5, 1.0),
               handlelength=2.6, columnspacing=2.0)
    fig.tight_layout(rect=(0, 0, 1, 0.9), w_pad=0.8)
    for ext in ("pdf", "png"):
        fig.savefig(a.dir / f"fig_fa_vs_sensitivity.{ext}", dpi=300, bbox_inches="tight")
    print("written", a.dir / "fig_fa_vs_sensitivity.pdf")


if __name__ == "__main__":
    main()
