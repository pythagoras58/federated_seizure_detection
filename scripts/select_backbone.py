"""Backbone selection (docs/03 §4), done ONCE, centrally, on fold 0's training and
validation patients only. Test patients are never loaded.

For each candidate x seed: Adam (lr 1e-3, wd 1e-4), batch 256 at 1:4 ictal:interictal,
epochs of --batches batches, early stopping on validation AUPRC (true prevalence,
patience --patience, at most --epochs). Records params, seconds/epoch, best val AUPRC/AUROC.

Pre-specified decision rule: take the best mean validation AUPRC over seeds; among
candidates whose mean is within --tol (0.02) of it, choose the one with the fewest
parameters. The chosen name is written to decision.txt and frozen for all methods.

Outputs into <out>/logs/<timestamp>_backbone/: results.csv (one row per run),
curves.json (per-epoch history), decision.txt, run.json, run.log.

Usage:
  F:\\tfei_env\\Scripts\\python.exe scripts\\select_backbone.py
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tfei.data.windows import BalancedBatches, load_windows  # noqa: E402
from tfei.models.backbones import BACKBONES, build, n_params  # noqa: E402
from tfei.runlog import mark_ok, start_run  # noqa: E402
from tfei.train import predict, seed_all, train_epoch, window_metrics  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, default=Path(r"F:\tfei_data\cache\s15"))
    ap.add_argument("--splits", type=Path, default=Path(r"F:\tfei_data\splits\splits.json"))
    ap.add_argument("--out", type=Path, default=Path(r"F:\tfei_data\backbone"))
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--models", nargs="*", default=list(BACKBONES))
    ap.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2])
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batches", type=int, default=400)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--tol", type=float, default=0.02)
    ap.add_argument("--max-patients", type=int, default=0, help="smoke test only: limit patients")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    out = start_run(a.out, "backbone", a, inputs=[a.splits])

    fold = json.loads(a.splits.read_text())["folds"][a.fold]
    tr_p, va_p = fold["train"], fold["val"]
    if a.max_patients:
        tr_p, va_p = tr_p[:a.max_patients], va_p[:1]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device {device} {torch.cuda.get_device_name(0) if device.type == 'cuda' else ''}")
    tr, va = load_windows(a.cache, tr_p), load_windows(a.cache, va_p)
    print(f"fold {a.fold} train {tr_p}: {tr.summary()}\n        val {va_p}: {va.summary()}")

    rows, curves = [], {}
    for name in a.models:
        for seed in a.seeds:
            seed_all(seed)
            model = build(name).to(device)
            opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
            batches = BalancedBatches(tr.y, n_batches=a.batches, seed=seed)
            best, best_ep, hist, secs = None, -1, [], []
            for ep in range(a.epochs):
                st = train_epoch(model, tr, batches, opt, device)
                m = window_metrics(va.y, predict(model, va, device), va.w)
                hist.append(dict(epoch=ep, loss=st["loss"], sec=st["sec"], **m))
                secs.append(st["sec"])
                if best is None or m["auprc"] > best["auprc"]:
                    best, best_ep = m, ep
                    torch.save(model.state_dict(), out / f"{name}_s{seed}.pt")
                print(f"{name} s{seed} ep{ep:02d} loss {st['loss']:.4f} val AUPRC {m['auprc']:.4f} "
                      f"AUROC {m['auroc']:.4f} ({st['sec']:.0f}s)")
                if ep - best_ep >= a.patience:
                    break
            rows.append(dict(model=name, seed=seed, params=n_params(model), best_epoch=best_ep,
                             epochs_run=len(hist), sec_per_epoch=round(float(np.mean(secs)), 1),
                             val_auprc=round(best["auprc"], 4), val_auroc=round(best["auroc"], 4)))
            curves[f"{name}_s{seed}"] = hist
            (out / "curves.json").write_text(json.dumps(curves, indent=1))
            with open(out / "results.csv", "w", newline="") as f:
                w = csv.DictWriter(f, list(rows[0]))
                w.writeheader()
                w.writerows(rows)

    summ = {}
    for name in a.models:
        r = [x for x in rows if x["model"] == name]
        summ[name] = dict(params=r[0]["params"], sec=np.mean([x["sec_per_epoch"] for x in r]),
                          auprc=np.mean([x["val_auprc"] for x in r]), sd=np.std([x["val_auprc"] for x in r]),
                          auroc=np.mean([x["val_auroc"] for x in r]))
    best_auprc = max(s["auprc"] for s in summ.values())
    ok = [n for n, s in summ.items() if s["auprc"] >= best_auprc - a.tol]
    choice = min(ok, key=lambda n: summ[n]["params"])
    lines = [f"Backbone selection, fold {a.fold} train/val only, seeds {a.seeds}",
             f"rule: best mean val AUPRC; within {a.tol} of it -> fewest params", "",
             f"{'model':<12}{'params':>9}{'s/epoch':>9}{'AUPRC':>8}{'±sd':>7}{'AUROC':>8}"]
    for n, s in summ.items():
        lines.append(f"{n:<12}{s['params']:>9}{s['sec']:>9.1f}{s['auprc']:>8.4f}{s['sd']:>7.4f}"
                     f"{s['auroc']:>8.4f}{'  <- chosen' if n == choice else ''}")
    lines += ["", f"CHOSEN: {choice}"]
    txt = "\n".join(lines)
    (out / "decision.txt").write_text(txt)
    print("\n" + txt)
    mark_ok()


if __name__ == "__main__":
    main()
