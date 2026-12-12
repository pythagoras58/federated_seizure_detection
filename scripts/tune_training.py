"""Training-recipe tuning for the frozen backbone (CNN-BiLSTM), fold 0 train/val only.

Why: in backbone selection the best validation epoch was 0-2 in 10/12 runs (fast
cross-patient overfitting; docs/07). This tunes learning rate and augmentation with
SHORTER epochs (100 batches) so early stopping can resolve the peak. Test patients are
never loaded.

Pre-specified grid: lr in {1e-3, 3e-4, 1e-4} x augmentation in {off, on}; weight decay
1e-4; batch 256 at 1:4; at most --epochs epochs, early stopping patience --patience on
validation AUPRC (true prevalence); seeds 0, 1, 2.

Pre-specified decision rule: highest mean best-val AUPRC over seeds; among configs within
--tol (0.02) of it, the one with the highest mean *plateau* AUPRC (mean over the 5 epochs
centred on the best epoch) -- a flatter peak is easier to hit in federated training.
The chosen recipe is written to recipe.json and frozen for all methods.

Outputs into <out>/logs/<timestamp>_tuning/: results.csv, curves.json, decision.txt,
recipe.json, run.json, run.log.

Usage:
  F:\\tfei_env\\Scripts\\python.exe scripts\\tune_training.py
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tfei.data.augment import augment  # noqa: E402
from tfei.data.windows import BalancedBatches, load_windows  # noqa: E402
from tfei.models.backbones import build  # noqa: E402
from tfei.runlog import mark_ok, start_run  # noqa: E402
from tfei.train import predict, seed_all, train_epoch, window_metrics  # noqa: E402

BACKBONE = "cnn_bilstm"  # frozen by docs/07
LRS, AUGS, WD = [1e-3, 3e-4, 1e-4], [False, True], 1e-4


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, default=Path(r"F:\tfei_data\cache\s15"))
    ap.add_argument("--splits", type=Path, default=Path(r"F:\tfei_data\splits\splits.json"))
    ap.add_argument("--out", type=Path, default=Path(r"F:\tfei_data\tuning"))
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2])
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batches", type=int, default=100)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--tol", type=float, default=0.02)
    ap.add_argument("--max-patients", type=int, default=0, help="smoke test only: limit patients")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    out = start_run(a.out, "tuning", a, inputs=[a.splits])

    fold = json.loads(a.splits.read_text())["folds"][a.fold]
    tr_p, va_p = fold["train"], fold["val"]
    if a.max_patients:
        tr_p, va_p = tr_p[:a.max_patients], va_p[:1]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tr, va = load_windows(a.cache, tr_p), load_windows(a.cache, va_p)
    print(f"device {device}; fold {a.fold} train: {tr.summary()}; val {va_p}: {va.summary()}")

    configs = [dict(lr=lr, augment=aug, weight_decay=WD) for lr, aug in itertools.product(LRS, AUGS)]
    rows, curves = [], {}
    for cfg in configs:
        tag = f"lr{cfg['lr']:g}_aug{int(cfg['augment'])}"
        for seed in a.seeds:
            seed_all(seed)
            model = build(BACKBONE).to(device)
            opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=WD)
            batches = BalancedBatches(tr.y, n_batches=a.batches, seed=seed)
            hist, best_ep = [], 0
            for ep in range(a.epochs):
                st = train_epoch(model, tr, batches, opt, device, augment=augment if cfg["augment"] else None)
                m = window_metrics(va.y, predict(model, va, device), va.w)
                hist.append(dict(epoch=ep, loss=st["loss"], **m))
                if m["auprc"] > hist[best_ep]["auprc"]:
                    best_ep = ep
                print(f"{tag} s{seed} ep{ep:02d} loss {st['loss']:.4f} val AUPRC {m['auprc']:.4f} "
                      f"AUROC {m['auroc']:.4f}")
                if ep - best_ep >= a.patience:
                    break
            au = [h["auprc"] for h in hist]
            plateau = float(np.mean(au[max(0, best_ep - 2):best_ep + 3]))
            rows.append(dict(config=tag, seed=seed, best_epoch=best_ep, epochs_run=len(hist),
                             val_auprc=round(au[best_ep], 4), val_auroc=round(hist[best_ep]["auroc"], 4),
                             plateau_auprc=round(plateau, 4), last_auprc=round(au[-1], 4)))
            curves[f"{tag}_s{seed}"] = hist
            (out / "curves.json").write_text(json.dumps(curves, indent=1))
            with open(out / "results.csv", "w", newline="") as f:
                w = csv.DictWriter(f, list(rows[0]))
                w.writeheader()
                w.writerows(rows)

    summ = {}
    for cfg in configs:
        tag = f"lr{cfg['lr']:g}_aug{int(cfg['augment'])}"
        r = [x for x in rows if x["config"] == tag]
        summ[tag] = dict(cfg=cfg, auprc=np.mean([x["val_auprc"] for x in r]), sd=np.std([x["val_auprc"] for x in r]),
                         plateau=np.mean([x["plateau_auprc"] for x in r]), auroc=np.mean([x["val_auroc"] for x in r]),
                         best_ep=np.mean([x["best_epoch"] for x in r]))
    top = max(s["auprc"] for s in summ.values())
    choice = max((t for t, s in summ.items() if s["auprc"] >= top - a.tol), key=lambda t: summ[t]["plateau"])
    lines = [f"Training-recipe tuning ({BACKBONE}), fold {a.fold} train/val only, seeds {a.seeds}",
             f"epoch = {a.batches} batches; rule: best mean val AUPRC, within {a.tol} -> highest plateau", "",
             f"{'config':<16}{'AUPRC':>8}{'±sd':>7}{'plateau':>9}{'AUROC':>8}{'best ep':>9}"]
    for t, s in summ.items():
        lines.append(f"{t:<16}{s['auprc']:>8.4f}{s['sd']:>7.4f}{s['plateau']:>9.4f}{s['auroc']:>8.4f}"
                     f"{s['best_ep']:>9.1f}{'  <- chosen' if t == choice else ''}")
    lines += ["", f"CHOSEN: {choice}"]
    txt = "\n".join(lines)
    (out / "decision.txt").write_text(txt)
    recipe = dict(backbone=BACKBONE, **summ[choice]["cfg"], batch=256, pos_frac=0.2,
                  batches_per_epoch=a.batches, max_epochs=a.epochs, patience=a.patience)
    (out / "recipe.json").write_text(json.dumps(recipe, indent=1))
    print("\n" + txt)
    mark_ok()


if __name__ == "__main__":
    main()
