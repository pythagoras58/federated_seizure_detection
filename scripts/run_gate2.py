"""Gate 2 batch: does quality tempering help under artifact-skewed clients?

Stage `tune` (fold 0, quality partition, seed 0, VALIDATION AUPRC only). Grid fixed in
advance; every method gets a comparable search:
    fisher (B6) : lam_rel in {0.01, 0.1, 1}
    qtla   (P)  : gamma in {0.5, 1, 2} x lam_rel in {0.01, 0.1, 1}
    fedprox(B4) : mu in {0.001, 0.01, 0.1}
Rule: per method, the setting with the highest best-round validation AUPRC.
Written to <root>/tuned.json.

Stage `main` (quality partition, all 6 folds x seeds 0, 1, 2): fedavg, fedprox, trimmed,
fisher, qtla with the tuned settings. Then the report.

Gate 2 criterion (pre-specified): QTLA vs B6 test AUPRC (true prevalence, cached test
windows) over the 18 paired fold x seed units; pass if QTLA's mean is higher and the
one-sided Wilcoxon signed-rank p < 0.05. Event-level evaluation follows separately.

Every run is a separate scripts/run_fl.py process with its own logged folder under
<root>/<stage>/<tag>/; finished runs (status ok) are skipped, so this script can be
stopped and restarted at any time.

Usage:
  F:\\tfei_env\\Scripts\\python.exe scripts\\run_gate2.py --stage tune
  F:\\tfei_env\\Scripts\\python.exe scripts\\run_gate2.py --stage main
  F:\\tfei_env\\Scripts\\python.exe scripts\\run_gate2.py --stage report
  F:\\tfei_env\\Scripts\\python.exe scripts\\run_gate2.py --stage control   (added after Gate 2)

Gate 2b (added 6 Dec 2026, after the severity sweep, scripts/run_severity.py, selected
~80% corrupted time on 3 of 5 clients): the main stage again with a new --root, the
Gate 2 tuned settings (--tuned, NOT re-tuned) and, after --, --art-cache <s15_art160>
--art-clients 0 1 2. Same pre-specified criterion as Gate 2 (QTLA vs B6, test AUPRC,
one-sided Wilcoxon p < 0.05 and positive mean); QTLA vs FedAvg is reported as secondary.
"""
from __future__ import annotations

import argparse
import itertools
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tfei.runlog import mark_ok, start_run  # noqa: E402

PY = sys.executable
RUN_FL = Path(__file__).resolve().parent / "run_fl.py"
RECIPE = Path(r"F:\tfei_data\tuning\logs\20261203-220632_tuning\recipe.json")
LAMS, GAMMAS, MUS = [0.01, 0.1, 1.0], [0.5, 1.0, 2.0], [0.001, 0.01, 0.1]
MAIN_METHODS = ["fedavg", "fedprox", "trimmed", "fisher", "qtla"]


def tag(method, fold, seed, gamma=None, lam=None, mu=None):
    t = f"{method}_f{fold}_s{seed}"
    if gamma is not None:
        t += f"_g{gamma:g}"
    if lam is not None:
        t += f"_l{lam:g}"
    if mu is not None:
        t += f"_mu{mu:g}"
    return t


def finished(run_root: Path) -> dict | None:
    for d in sorted((run_root / "logs").glob("*_fl_*"), reverse=True) if (run_root / "logs").exists() else []:
        try:
            if json.loads((d / "run.json").read_text())["status"] == "ok":
                return json.loads((d / "summary.json").read_text())
        except (FileNotFoundError, KeyError, json.JSONDecodeError):
            continue
    return None


def run(root: Path, stage: str, method, fold, seed, extra: dict, a, partition="quality") -> dict | None:
    t = tag(method, fold, seed, extra.get("gamma"), extra.get("lam_rel"), extra.get("mu"))
    out = root / stage / t
    done = finished(out)
    if done:
        print(f"[skip] {t} (done)")
        return done
    cmd = [PY, str(RUN_FL), "--method", method, "--partition", partition, "--fold", str(fold),
           "--seed", str(seed), "--recipe", str(a.recipe), "--out", str(out)]
    for k, v in extra.items():
        cmd += [f"--{k.replace('_', '-')}", str(v)]
    cmd += a.passthrough
    print(f"[run ] {t}", flush=True)
    r = subprocess.run(cmd, capture_output=True, text=True)
    s = finished(out)
    if r.returncode != 0 or s is None:
        print(f"[FAIL] {t} exit {r.returncode}\n{r.stderr[-2000:]}")
        return None
    print(f"       val AUPRC {s['val']['auprc']:.4f}  test AUPRC {s['test_cached_windows']['auprc']:.4f} "
          f"(best round {s['best_round']})", flush=True)
    return s


def stage_tune(root, a):
    grid = [("fisher", dict(lam_rel=l)) for l in LAMS]
    grid += [("qtla", dict(gamma=g, lam_rel=l)) for g, l in itertools.product(GAMMAS, LAMS)]
    grid += [("fedprox", dict(mu=m)) for m in MUS]
    res = {}
    for method, extra in grid:
        s = run(root, "tune", method, 0, 0, extra, a)
        if s:
            res.setdefault(method, []).append((s["val"]["auprc"], extra))
    tuned, lines = {}, ["Gate 2 tuning: fold 0, quality partition, seed 0, validation AUPRC", ""]
    for method, rows in res.items():
        for v, e in sorted(rows, key=lambda r: -r[0]):
            lines.append(f"{method:<8} {json.dumps(e):<36} val AUPRC {v:.4f}")
        tuned[method] = max(rows, key=lambda r: r[0])[1]
        lines.append(f"  -> chosen {json.dumps(tuned[method])}\n")
    (root / "tuned.json").write_text(json.dumps(tuned, indent=1))
    (root / "tuning_report.txt").write_text("\n".join(lines))
    print("\n".join(lines))


def stage_main(root, a):
    tuned = json.loads(a.tuned.read_text())
    for fold, seed in itertools.product(a.folds, a.seeds):
        for method in a.methods:
            run(root, "main", method, fold, seed, tuned.get(method, {}), a, partition=a.partition)


def stage_report(root, a):
    tuned = json.loads(a.tuned.read_text())
    res, corr = {}, set()
    for method in a.methods:
        e = tuned.get(method, {})
        for fold, seed in itertools.product(a.folds, a.seeds):
            s = finished(root / "main" / tag(method, fold, seed, e.get("gamma"), e.get("lam_rel"), e.get("mu")))
            if s:
                res[(method, fold, seed)] = (s["val"]["auprc"], s["test_cached_windows"]["auprc"],
                                             s["test_cached_windows"]["auroc"])
                corr.add((str(s.get("art_clients", "fold default [0, 1]")),
                          Path(str(s.get("art_cache") or "s15_art30")).name))
    lines = [f"Gate 2 report ({root.name}): quality partition; corrupted clients / artifact cache: "
             + "; ".join(f"{c} / {k}" for c, k in sorted(corr)),
             f"tuned settings: {a.tuned}",
             "test = cached test windows at true prevalence; mean ± SD over fold x seed units", "",
             f"{'method':<9}{'n':>4}{'val AUPRC':>16}{'test AUPRC':>16}{'test AUROC':>16}"]
    for m in a.methods:
        v = np.array([res[k] for k in res if k[0] == m])
        if len(v):
            lines.append(f"{m:<9}{len(v):>4}" + "".join(f"{v[:, i].mean():>10.4f} ±{v[:, i].std():.3f}" for i in range(3)))
    pairs = [(res[("qtla", f, s)][1], res[("fisher", f, s)][1]) for f, s in itertools.product(a.folds, a.seeds)
             if ("qtla", f, s) in res and ("fisher", f, s) in res]
    lines.append("")
    if len(pairs) >= 6:
        q, b = np.array(pairs).T
        d = q - b
        p = wilcoxon(q, b, alternative="greater").pvalue
        verdict = "PASS" if d.mean() > 0 and p < 0.05 else "FAIL"
        lines += [f"Gate 2 (QTLA vs B6, test AUPRC, {len(d)} paired units): mean diff {d.mean():+.4f} "
                  f"(SD {d.std():.4f}), QTLA wins {int((d > 0).sum())}/{len(d)}, one-sided Wilcoxon p = {p:.4f}"
                  f"  -> {verdict}"]
        fa = [(res[("qtla", f, s)][1], res[("fedavg", f, s)][1]) for f, s in itertools.product(a.folds, a.seeds)
              if ("qtla", f, s) in res and ("fedavg", f, s) in res]
        if len(fa) >= 6:
            q2, b2 = np.array(fa).T
            lines.append(f"secondary (not the gate), QTLA vs FedAvg: mean diff {(q2 - b2).mean():+.4f}, "
                         f"QTLA wins {int((q2 > b2).sum())}/{len(fa)}, one-sided p = "
                         f"{wilcoxon(q2, b2, alternative='greater').pvalue:.4f}")
    else:
        lines.append(f"Gate 2: only {len(pairs)} paired units finished; need the main stage to complete")
    txt = "\n".join(lines)
    (root / "gate2_report.txt").write_text(txt)
    print(txt)


def stage_control(root, a):
    """Added 6 Dec 2026, after Gate 2 failed: do the injected artifacts hurt at all?
    FedAvg on the same 5 clients without corruption (balanced partition), same folds,
    seeds and recipe. Pre-specified reading: artifacts hurt if clean FedAvg test AUPRC
    is higher than quality-partition FedAvg (one-sided Wilcoxon p < 0.05, 18 pairs)."""
    for fold, seed in itertools.product(a.folds, a.seeds):
        run(root, "control", "fedavg", fold, seed, {}, a, partition="balanced")
    rows = []
    for fold, seed in itertools.product(a.folds, a.seeds):
        c = finished(root / "control" / tag("fedavg", fold, seed))
        q = finished(root / "main" / tag("fedavg", fold, seed))
        if c and q:
            rows.append((fold, seed, c["val"]["auprc"], q["val"]["auprc"],
                         c["test_cached_windows"]["auprc"], q["test_cached_windows"]["auprc"]))
    lines = ["Control: FedAvg clean (balanced) vs artifact-corrupted (quality partition)", "",
             f"{'fold':>4}{'seed':>5}{'val clean':>11}{'val art':>9}{'test clean':>12}{'test art':>10}"]
    lines += [f"{f:>4}{s:>5}{vc:>11.4f}{vq:>9.4f}{tc:>12.4f}{tq:>10.4f}" for f, s, vc, vq, tc, tq in rows]
    lines.append("")
    if len(rows) >= 6:
        r = np.array([x[2:] for x in rows])
        for name, c, q in [("val", r[:, 0], r[:, 1]), ("test", r[:, 2], r[:, 3])]:
            d = c - q
            p = wilcoxon(c, q, alternative="greater").pvalue
            lines.append(f"{name:<5} clean {c.mean():.4f} vs artifact {q.mean():.4f}: diff {d.mean():+.4f} "
                         f"(SD {d.std():.4f}), clean wins {int((d > 0).sum())}/{len(d)}, one-sided p = {p:.4f}")
        d = r[:, 2] - r[:, 3]
        hurt = d.mean() > 0 and wilcoxon(r[:, 2], r[:, 3], alternative="greater").pvalue < 0.05
        lines.append(f"-> artifacts {'DO' if hurt else 'do NOT detectably'} hurt FedAvg (test AUPRC, pre-specified)")
    else:
        lines.append(f"only {len(rows)} paired units; need control and main stages complete")
    txt = "\n".join(lines)
    (root / "control_report.txt").write_text(txt)
    print(txt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["tune", "main", "report", "control"], required=True)
    ap.add_argument("--root", type=Path, default=Path(r"F:\tfei_data\gate2"))
    ap.add_argument("--recipe", type=Path, default=RECIPE)
    ap.add_argument("--folds", nargs="*", type=int, default=[0, 1, 2, 3, 4, 5])
    ap.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2])
    ap.add_argument("--methods", nargs="*", default=MAIN_METHODS, choices=MAIN_METHODS)
    ap.add_argument("--tuned", type=Path, help="tuned.json (default: <root>/tuned.json)")
    ap.add_argument("--partition", default="quality", choices=["quality", "balanced", "pooled", "pooled_quality"],
                    help="main stage only; pooled = centralised reference (one client, all training patients)")
    ap.add_argument("passthrough", nargs=argparse.REMAINDER,
                    help="extra args for run_fl.py after '--' (smoke tests only)")
    a = ap.parse_args()
    a.passthrough = [x for x in a.passthrough if x != "--"]
    a.root.mkdir(parents=True, exist_ok=True)
    a.tuned = a.tuned or a.root / "tuned.json"
    if a.stage in ("main", "report") and not a.tuned.exists():
        sys.exit(f"missing {a.tuned} (nothing run)")
    start_run(a.root, f"gate2_{a.stage}", a, inputs=[a.recipe])
    {"tune": stage_tune, "main": stage_main, "report": stage_report,
     "control": stage_control}[a.stage](a.root, a)
    mark_ok()


if __name__ == "__main__":
    main()
