#!/usr/bin/env bash
# Centralised reference (B1): all training patients pooled at one site, same recipe, folds,
# seeds, early stopping and evaluation as the federated runs. The pooled training data are
# clean (no artifact clients), i.e. the same patients as the clean-client FedAvg control.
# Logged and resumable; run from ~/tfei inside tmux:  bash code/scripts/run_central_all.sh
set -euo pipefail
T=${T:-$HOME/tfei}
PY=$T/env/bin/python
S=$T/code/scripts
D=$T/data
RAW=$D/chbmit-1.0.0/chb-mit-scalp-eeg-database-1.0.0
for f in "$D/processed_art30/manifest.csv" "$D/processed_art160/manifest.csv" "$D/gate2/tuned.json"; do
  [ -e "$f" ] || { echo "missing $f (nothing run)"; exit 1; }
done

echo "== 1/3 train: fedavg on one pooled client, 6 folds x 3 seeds"
$PY $S/run_gate2.py --stage main --root $D/central --tuned $D/gate2/tuned.json --recipe $D/recipe.json \
  --methods fedavg --partition pooled -- --cache $D/cache/s15 --splits $D/splits/splits.json

echo "== 2/3 continuous inference (clean, ~26%, ~80% corrupted test recordings)"
$PY $S/infer_continuous.py --gate-root $D/central --methods fedavg \
  --cond clean=$D/processed --cond art30=$D/processed_art30 --cond art160=$D/processed_art160 \
  --raw $RAW --splits $D/splits/splits.json --out $D/continuous_central

echo "== 3/3 event-level report (same rules as Gate 3)"
$PY $S/gate3.py --cont $D/continuous_central --cond art30 --extra-conds art160 --methods fedavg --primary fedavg
echo "report: $D/continuous_central/gate3_report.txt"
