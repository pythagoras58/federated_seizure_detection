"""Build the fixed patient-grouped folds and simulated client partitions (docs/03 §3).

Reads <processed>/manifest.csv and writes <out>/splits.json and <out>/patients.csv.
Every method and every seed uses these same splits; re-running with the same --seed
gives identical output.

Per fold:
  test   : 3-4 patients (6 folds over 22 patient units), stratified by seizure count
  val    : 3 training-side patients (one per seizure-count tertile, all with >=1 seizure)
  train  : the rest
  clients: 5 simulated partitions of the train patients
     balanced  - greedy equalisation of window and seizure counts
     quantity  - Dirichlet(alpha=0.5) over clients (quantity skew)
     label     - first 2 clients receive only patients with <=2 seizures (label skew)
     quality   - the balanced partition; artifacts are injected into `artifact_clients`
                 at training time (docs/03 §5), not here

Usage:
  F:\\tfei_env\\Scripts\\python.exe scripts\\make_splits.py
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tfei.runlog import mark_ok, start_run  # noqa: E402

N_FOLDS, N_CLIENTS, N_VAL = 6, 5, 3


def patient_table(manifest: Path) -> dict[str, dict]:
    pt = defaultdict(lambda: dict(n_files=0, n_windows=0, n_seizures=0, ictal_s=0.0, cases=set()))
    dropped = []
    with open(manifest, newline="") as f:
        for r in csv.DictReader(f):
            if r["status"] != "ok":
                dropped.append(f'{r["case"]}/{r["file"]}: {r["reason"]}')
                continue
            p = pt[r["patient"]]
            p["n_files"] += 1
            p["n_windows"] += int(r["n_windows"])
            p["n_seizures"] += int(r["n_seizures"])
            p["ictal_s"] += float(r["ictal_s"])
            p["cases"].add(r["case"])
    if dropped:
        print(f"{len(dropped)} dropped files (excluded):", *dropped, sep="\n  ")
    return dict(pt)


def make_folds(pt: dict, rng: np.random.Generator) -> list[list[str]]:
    # snake assignment over patients sorted by seizure count (random tie-break) -> each fold
    # gets patients with many and few seizures
    ids = sorted(pt, key=lambda p: (-pt[p]["n_seizures"], rng.random()))
    folds = [[] for _ in range(N_FOLDS)]
    order = list(range(N_FOLDS))
    for i in range(0, len(ids), N_FOLDS):
        o = order if (i // N_FOLDS) % 2 == 0 else order[::-1]
        for p, k in zip(ids[i:i + N_FOLDS], o):
            folds[k].append(p)
    return [sorted(f) for f in folds]


def pick_val(train: list[str], pt: dict, rng: np.random.Generator) -> list[str]:
    cand = sorted([p for p in train if pt[p]["n_seizures"] >= 1], key=lambda p: pt[p]["n_seizures"])
    tertiles = np.array_split(np.array(cand), N_VAL)
    return sorted(str(rng.choice(t)) for t in tertiles if len(t))


def balanced(train: list[str], pt: dict) -> list[list[str]]:
    W = sum(pt[p]["n_windows"] for p in train)
    S = max(1, sum(pt[p]["n_seizures"] for p in train))
    load = np.zeros(N_CLIENTS)
    cl = [[] for _ in range(N_CLIENTS)]
    for p in sorted(train, key=lambda p: (-pt[p]["n_seizures"], -pt[p]["n_windows"], p)):
        k = int(np.argmin(load))
        cl[k].append(p)
        load[k] += pt[p]["n_windows"] / W + pt[p]["n_seizures"] / S
    return [sorted(c) for c in cl]


def quantity_skew(train: list[str], rng: np.random.Generator, alpha=0.5) -> list[list[str]]:
    for _ in range(1000):
        prob = rng.dirichlet([alpha] * N_CLIENTS)
        assign = rng.choice(N_CLIENTS, size=len(train), p=prob)
        if len(set(assign)) == N_CLIENTS:  # every client gets >=1 patient
            break
    cl = [[] for _ in range(N_CLIENTS)]
    for p, k in zip(sorted(train), assign):
        cl[int(k)].append(p)
    return cl


def label_skew(train: list[str], pt: dict, rng: np.random.Generator) -> list[list[str]]:
    low = [p for p in train if pt[p]["n_seizures"] <= 2]
    high = [p for p in train if pt[p]["n_seizures"] > 2]
    rng.shuffle(low)
    rng.shuffle(high)
    cl = [[] for _ in range(N_CLIENTS)]
    for i, p in enumerate(low):  # low-seizure patients go to clients 0-1 ...
        cl[i % 2].append(p)
    if len(low) < 2:
        print("  warning: fewer than 2 low-seizure patients; label skew is weak in this fold")
    for i, p in enumerate(high):  # ... the rest to clients 2-4
        cl[2 + i % 3].append(p)
    return [sorted(c) for c in cl]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--processed", type=Path, default=Path(r"F:\tfei_data\processed"))
    ap.add_argument("--out", type=Path, default=Path(r"F:\tfei_data\splits"))
    ap.add_argument("--seed", type=int, default=2027)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    a.out.mkdir(parents=True, exist_ok=True)
    start_run(a.out, "splits", a, inputs=[a.processed / "manifest.csv"])

    pt = patient_table(a.processed / "manifest.csv")
    tot_sz = sum(p["n_seizures"] for p in pt.values())
    print(f"patients: {len(pt)}  seizures: {tot_sz}  hours: "
          f"{sum(p['n_windows'] for p in pt.values()) / 3600:.1f}")
    if len(pt) != 22 or tot_sz != 182:
        print("  warning: expected 22 patients / 182 seizures (is preprocessing finished?)")

    folds = []
    for k, test in enumerate(make_folds(pt, rng)):
        rest = sorted(p for p in pt if p not in test)
        val = pick_val(rest, pt, rng)
        train = [p for p in rest if p not in val]
        bal = balanced(train, pt)
        folds.append(dict(
            fold=k, test=test, val=val, train=train,
            clients=dict(balanced=bal, quantity=quantity_skew(train, rng),
                         label=label_skew(train, pt, rng),
                         quality=dict(partition="balanced", artifact_clients=[0, 1])),
        ))
        sz = lambda ps: sum(pt[p]["n_seizures"] for p in ps)
        print(f"fold {k}: test {test} ({sz(test)} sz) | val {val} ({sz(val)} sz) | "
              f"train {len(train)} pts ({sz(train)} sz) | balanced client seizures "
              f"{[sz(c) for c in bal]}")

    a.out.mkdir(parents=True, exist_ok=True)
    meta = dict(seed=a.seed, n_folds=N_FOLDS, n_clients=N_CLIENTS, source=str(a.processed))
    (a.out / "splits.json").write_text(json.dumps(dict(meta=meta, folds=folds), indent=1))
    with open(a.out / "patients.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["patient", "cases", "n_files", "hours", "n_seizures", "ictal_s"])
        for p in sorted(pt):
            d = pt[p]
            w.writerow([p, "+".join(sorted(d["cases"])), d["n_files"],
                        round(d["n_windows"] / 3600, 2), d["n_seizures"], d["ictal_s"]])
    print(f"wrote {a.out / 'splits.json'} and patients.csv")
    mark_ok()


if __name__ == "__main__":
    main()
