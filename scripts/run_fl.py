"""One federated (or pooled/centralised) training run on one fold.

  --method     fedavg | fedprox | trimmed | fisher (B6, gamma=0) | qtla (TFEI, gamma>0)
  --partition  balanced | quantity | label | quality | pooled
               quality = balanced clients, with the fold's artifact_clients read from the
               artifact-corrupted cache (--art-cache); pooled_quality = one client holding
               all training patients, those of the fold's artifact_clients (or --art-clients)
               read from --art-cache (centralised twin of `quality`); pooled = one client holding all
               training patients (centralised reference B1, use --method fedavg)

Quality model q: fitted on the fold's VALIDATION patients (the server's held-out,
label-free reference set) and broadcast; each client scores its own windows locally.
Every round: each client starts from the global model, trains --local-steps batches
(1:4), uploads its weights (+ diagonal Fisher for fisher/qtla); the server aggregates;
the global model is scored on validation patients (AUPRC, true prevalence). Early
stopping on validation; the best global model is kept. Test patients are scored once,
at the end, on the cached test windows (a quick check, not the final event-level
evaluation).

Outputs into <out>/logs/<timestamp>_fl_<method>_<partition>_f<fold>_s<seed>/:
  history.json (per round), summary.json, best_global.pt, precision.pt (fisher/qtla),
  run.json, run.log

Usage:
  F:\\tfei_env\\Scripts\\python.exe scripts\\run_fl.py --method qtla --partition quality --fold 0 --seed 0
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tfei.data.augment import augment as aug_fn  # noqa: E402
from tfei.data.quality import QualityModel  # noqa: E402
from tfei.data.windows import concat_windows, load_windows  # noqa: E402
from tfei.fl.core import METHODS, Client, aggregate, fisher_diag, local_update, upload_bytes  # noqa: E402
from tfei.models.backbones import build  # noqa: E402
from tfei.runlog import mark_ok, start_run  # noqa: E402
from tfei.train import predict, seed_all, window_metrics  # noqa: E402

DEFAULT_RECIPE = dict(backbone="cnn_bilstm", lr=1e-3, weight_decay=1e-4, augment=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=METHODS, required=True)
    ap.add_argument("--partition", choices=["balanced", "quantity", "label", "quality", "pooled", "pooled_quality"], required=True)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gamma", type=float, default=1.0, help="quality exponent (qtla only)")
    ap.add_argument("--mu", type=float, default=0.01, help="FedProx proximal weight")
    ap.add_argument("--lam-rel", type=float, default=0.01, help="prior precision, relative")
    ap.add_argument("--rounds", type=int, default=100)
    ap.add_argument("--local-steps", type=int, default=50)
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--fisher-samples", type=int, default=256)
    ap.add_argument("--recipe", type=Path, help="recipe.json from tune_training.py (default: built-in)")
    ap.add_argument("--cache", type=Path, default=Path(r"F:\tfei_data\cache\s15"))
    ap.add_argument("--art-cache", type=Path, default=Path(r"F:\tfei_data\cache\s15_art30"))
    ap.add_argument("--art-clients", nargs="*", type=int, default=None,
                    help="quality partition: client ids to corrupt (default: the fold's artifact_clients)")
    ap.add_argument("--splits", type=Path, default=Path(r"F:\tfei_data\splits\splits.json"))
    ap.add_argument("--out", type=Path, default=Path(r"F:\tfei_data\fl"))
    ap.add_argument("--max-patients", type=int, default=0, help="smoke test only")
    a = ap.parse_args()
    if a.method == "qtla" and a.gamma <= 0:
        ap.error("qtla needs --gamma > 0 (gamma = 0 is the fisher baseline)")
    gamma = a.gamma if a.method == "qtla" else 0.0
    a.out.mkdir(parents=True, exist_ok=True)
    recipe = json.loads(a.recipe.read_text()) if a.recipe else DEFAULT_RECIPE
    out = start_run(a.out, f"fl_{a.method}_{a.partition}_f{a.fold}_s{a.seed}", a,
                    inputs=[a.splits] + ([a.recipe] if a.recipe else []))
    print("recipe:", json.dumps(recipe))
    seed_all(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    fold = json.loads(a.splits.read_text())["folds"][a.fold]
    val_p, test_p = fold["val"], fold["test"]
    art_pts = []                                          # pooled_quality: corrupted patients
    if a.partition == "pooled":
        groups, art_ids = [fold["train"]], []
    elif a.partition == "pooled_quality":
        bal = fold["clients"]["balanced"]
        ids = a.art_clients if a.art_clients is not None else fold["clients"]["quality"]["artifact_clients"]
        art_pts = [p for i in ids for p in bal[i]]
        groups, art_ids = [[p for g in bal for p in g]], [0]
        assert sorted(groups[0]) == sorted(fold["train"]), "balanced clients do not cover the train set"
    elif a.partition == "quality":
        groups, art_ids = fold["clients"]["balanced"], fold["clients"]["quality"]["artifact_clients"]
        if a.art_clients is not None:
            art_ids = a.art_clients
    else:
        groups, art_ids = fold["clients"][a.partition], []
    if a.max_patients:
        groups = [g[:a.max_patients] for g in groups[:3]]
        val_p, test_p = val_p[:1], test_p[:1]

    va = load_windows(a.cache, val_p)
    qm = QualityModel().fit(va.sqi)                       # server reference set, label-free
    (out / "quality_model.json").write_text(json.dumps(qm.to_dict(), indent=1))
    clients = []
    for cid, pts in enumerate(groups):
        art = cid in art_ids
        if a.partition == "pooled_quality":
            clean_p, corr_p = [p for p in pts if p not in art_pts], [p for p in pts if p in art_pts]
            assert clean_p and corr_p, (clean_p, corr_p)
            ws = concat_windows([load_windows(a.cache, clean_p), load_windows(a.art_cache, corr_p)])
            print(f"pooled_quality: {len(art_pts)}/{len(pts)} patients from {a.art_cache}: {art_pts}")
        else:
            ws = load_windows(a.art_cache if art else a.cache, pts)
        q = qm.q(ws.sqi)[0]
        c = Client(cid, pts, ws, q, float(ws.w.sum()), art)
        clients.append(c)
        extra = ""
        if art:
            frac = ws.art_frac
            extra = (f" ARTIFACT: {100 * (frac > 0).mean():.0f}% windows touched; mean q "
                     f"{q[frac > 0].mean():.3f} (touched) vs {q[frac == 0].mean():.3f} (clean)")
        print(f"client {cid} {pts}: {ws.summary()}, mean q {q.mean():.3f}{extra}")
    print(f"val {val_p}: {va.summary()}")

    model = build(recipe["backbone"]).to(device)
    param_keys = {n for n, _ in model.named_parameters()}
    aug = aug_fn if recipe.get("augment") else None
    glob = {k: v.detach().clone() for k, v in model.state_dict().items()}
    hist, best, best_r = [], None, -1
    for r in range(a.rounds):
        t0 = time.time()
        states, fishers, losses = [], [], []
        for c in clients:
            model.load_state_dict(glob)
            losses.append(local_update(model, c, device, steps=a.local_steps, lr=recipe["lr"],
                                       wd=recipe["weight_decay"], gamma=gamma,
                                       mu=a.mu if a.method == "fedprox" else 0.0,
                                       seed=a.seed * 100_000 + r * 100 + c.cid, augment=aug))
            if a.method in ("fisher", "qtla"):
                fishers.append(fisher_diag(model, c, device, n_samples=a.fisher_samples, gamma=gamma,
                                           seed=a.seed * 100_000 + r * 100 + c.cid))
            states.append({k: v.detach().clone() for k, v in model.state_dict().items()})
        glob, prec = aggregate(a.method, states, [c.n for c in clients], param_keys,
                               fishers or None, a.lam_rel)
        model.load_state_dict(glob)
        m = window_metrics(va.y, predict(model, va, device), va.w)
        hist.append(dict(round=r, client_loss=[round(x, 5) for x in losses], sec=round(time.time() - t0, 1), **m))
        if best is None or m["auprc"] > best["auprc"]:
            best, best_r = m, r
            torch.save(glob, out / "best_global.pt")
            if prec is not None:
                torch.save(prec, out / "precision.pt")
        print(f"round {r:03d} val AUPRC {m['auprc']:.4f} AUROC {m['auroc']:.4f} "
              f"loss {np.mean(losses):.4f} ({hist[-1]['sec']:.0f}s)")
        (out / "history.json").write_text(json.dumps(hist, indent=1))
        if r - best_r >= a.patience:
            print(f"early stop: no val improvement for {a.patience} rounds")
            break

    model.load_state_dict(torch.load(out / "best_global.pt"))
    te = load_windows(a.cache, test_p)
    tm = window_metrics(te.y, predict(model, te, device), te.w)
    summ = dict(method=a.method, partition=a.partition, fold=a.fold, seed=a.seed, gamma=gamma,
                art_clients=list(art_ids), art_patients=art_pts, art_cache=str(a.art_cache) if art_ids else None,
                best_round=best_r, rounds_run=len(hist), val=best, test_cached_windows=tm,
                upload_bytes_per_client_round=upload_bytes(model, a.method), recipe=recipe)
    (out / "summary.json").write_text(json.dumps(summ, indent=1))
    print(f"best round {best_r}: val AUPRC {best['auprc']:.4f}; test (cached windows) "
          f"AUPRC {tm['auprc']:.4f} AUROC {tm['auroc']:.4f}")
    mark_ok()


if __name__ == "__main__":
    main()
