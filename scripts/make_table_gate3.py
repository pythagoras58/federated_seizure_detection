"""Table: Gate 3 operating points and controls (B6, 22 test patients), parsed directly from
gate3_report.txt and gate3_controls_report.txt so no number is retyped by hand.
Writes table_gate3.tex (IEEE, booktabs) and table_gate3.md.

Usage: python scripts/make_table_gate3.py --dir results/gate3
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

CONDS = [("clean", "Clean"), ("art30", r"$\sim$26\% corrupted"), ("art160", r"$\sim$80\% corrupted")]
ROWS = [("none", "No gating"), ("q", "Quality gating"), ("thr_matched", "Raised threshold$^\\dagger$"),
        ("shuffled", "Shuffled gate$^\\ddagger$")]


def fmt_p(p: float) -> str:
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", type=Path, default=Path("results/gate3"))
    a = ap.parse_args()
    ctl = (a.dir / "gate3_controls_report.txt").read_text()
    g3 = (a.dir / "gate3_report.txt").read_text()
    ops, cmp = {}, {}
    for m in re.finditer(r"^(clean|art30|art160)\s+(none|q|thr_matched|shuffled)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)", ctl, re.M):
        ops[(m[1], m[2])] = (float(m[3]), float(m[4]), float(m[5]))
    for m in re.finditer(r"^(clean|art30|art160)\s+q vs (none|thr_matched|shuffled)\s*: .*?q lower in (\d+)/(\d+) "
                         r"patients, one-sided Wilcoxon p = ([\d.]+)", ctl, re.M):
        cmp[(m[1], m[2])] = (int(m[3]), int(m[4]), float(m[5]))
    m = re.search(r"PRIMARY \(fisher, art30, q vs none, (\d+) test patients\).*?lower in (\d+)/(\d+)\), "
                  r"one-sided Wilcoxon p = ([\d.]+)", g3)
    primary = (int(m[2]), int(m[3]), float(m[4]))
    if ("art30", "none") in cmp:   # the controls script repeats the primary test; both must agree
        assert cmp[("art30", "none")][:2] == primary[:2] and abs(cmp[("art30", "none")][2] - primary[2]) < 1e-3, \
            (cmp[("art30", "none")], primary)
    cmp[("art30", "none")] = primary
    assert len(ops) == 12 and len(cmp) in (7, 9), (len(ops), len(cmp))

    tex = [r"\begin{table*}[t]", r"\centering",
           r"\caption{Event-level performance of B6 on the 22 test patients (6 folds $\times$ 3 seeds). "
           r"Sensitivity is pooled over seizures; false alarms (FA) per 24\,h are averaged over seeds per patient. "
           r"The last two columns compare quality gating against each row (one-sided Wilcoxon, per patient).}",
           r"\label{tab:gate3}", r"\setlength{\tabcolsep}{4pt}", r"\begin{tabular}{llccccc}", r"\toprule",
           r" & & & \multicolumn{2}{c}{FA/24\,h} & \multicolumn{2}{c}{Quality gating fewer FA} \\",
           r"\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
           r"Test data & Detector & Sens. & mean & median & patients & $p$ \\", r"\midrule"]
    md = ["| Test data | Detector | Sensitivity | FA/24h mean | FA/24h median | Quality gating fewer FA (patients) | p |",
          "|---|---|---|---|---|---|---|"]
    for ci, (c, cl) in enumerate(CONDS):
        for ri, (r, rl) in enumerate(ROWS):
            s, mean, med = ops[(c, r)]
            k = cmp.get((c, r))
            kc, pc = (f"{k[0]}/{k[1]}", fmt_p(k[2])) if k else ("--", "--")
            first = cl if ri == 0 else ""
            bold = r == "q"
            cells = [f"{s:.3f}", f"{mean:.1f}", f"{med:.1f}"]
            if bold:
                cells = [rf"\textbf{{{x}}}" for x in cells]
            tex.append(f"{first} & {rl} & " + " & ".join(cells) + f" & {kc} & {pc.replace('<', '$<$')} \\\\")
            md.append(f"| {cl.replace(chr(92) + 'sim', '~').replace('$', '').replace(chr(92) + '%', '%') if ri == 0 else ''} | "
                      f"{rl.replace('$^' + chr(92) + 'dagger$', ' †').replace('$^' + chr(92) + 'ddagger$', ' ‡')} | "
                      f"{s:.3f} | {mean:.1f} | {med:.1f} | {kc} | {pc} |")
        tex.append(r"\midrule" if ci < len(CONDS) - 1 else r"\bottomrule")
    tex += [r"\end{tabular}", r"\vspace{2pt}",
            r"\par\footnotesize{Thresholds and the quality cut-off are set per run on validation patients (clean). "
            r"Quality gating vs no gating on $\sim$26\% corrupted data is the pre-specified primary test; all other "
            r"comparisons are secondary. $^\dagger$Ungated detector with the threshold raised until its test "
            r"sensitivity matches quality gating (uses test labels, favouring this baseline). $^\ddagger$Quality-gate "
            r"mask circularly shifted within each recording (20 draws): same suppressed fraction, misaligned with "
            r"low-quality segments. On clean data no raise was needed, so that row equals no gating.}",
            r"\end{table*}"]
    (a.dir / "table_gate3.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")
    (a.dir / "table_gate3.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
