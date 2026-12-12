#!/usr/bin/env bash
# Centralised twin of Gate 2 (exploratory, added 7 Dec 2026): all training patients pooled at one site,
# with the patients of the fold's two artifact clients read from the ~26% artifact cache (s15_art30),
# i.e. the same corrupted data as federated FedAvg in Gate 2. Tests whether training on corrupted
# data, rather than federation, explains the lower inference-time false-alarm increase.
# Step 4-6 retrain federated FedAvg (quality partition, same cache) on this machine, so the
# clean-centralised / corrupted-centralised / corrupted-federated comparison is same-machine.
# Logged and resumable; run from ~/tfei inside tmux:  bash code/scripts/run_central_art_all.sh
set -euo pipefail
T=${T:-$HOME/tfei}
PY=$T/env/bin/python
S=$T/code/scripts
D=$T/data
RAW=$D/chbmit-1.0.0/chb-mit-scalp-eeg-database-1.0.0
for f in "$D/processed_art30/manifest.csv" "$D/processed_art160/manifest.csv" "$D/gate2/tuned.json" "$D/cache/s15_art30"; do
  [ -e "$f" ] || { echo "missing $f (nothing run)"; exit 1; }
done

echo "== 1/3 train: fedavg on one pooled client (2 clients' patients corrupted), 6 folds x 3 seeds"
$PY $S/run_gate2.py --stage main --root $D/central_art --tuned $D/gate2/tuned.json --recipe $D/recipe.json \
  --methods fedavg --partition pooled_quality -- --cache $D/cache/s15 --art-cache $D/cache/s15_art30 --splits $D/splits/splits.json

echo "== 2/3 continuous inference (clean, ~26%, ~80% corrupted test recordings)"
$PY $S/infer_continuous.py --gate-root $D/central_art --methods fedavg \
  --cond clean=$D/processed --cond art30=$D/processed_art30 --cond art160=$D/processed_art160 \
  --raw $RAW --splits $D/splits/splits.json --out $D/continuous_central_art

echo "== 3/3 event-level report (same rules as Gate 3)"
$PY $S/gate3.py --cont $D/continuous_central_art --cond art30 --extra-conds art160 --methods fedavg --primary fedavg
echo "report: $D/continuous_central_art/gate3_report.txt"

echo "== 4/6 train: federated fedavg, 2 of 5 clients corrupted (as Gate 2), on this machine"
$PY $S/run_gate2.py --stage main --root $D/fedavg_server --tuned $D/gate2/tuned.json --recipe $D/recipe.json   --methods fedavg --partition quality -- --cache $D/cache/s15 --art-cache $D/cache/s15_art30 --splits $D/splits/splits.json

echo "== 5/6 continuous inference (federated fedavg)"
$PY $S/infer_continuous.py --gate-root $D/fedavg_server --methods fedavg   --cond clean=$D/processed --cond art30=$D/processed_art30 --cond art160=$D/processed_art160   --raw $RAW --splits $D/splits/splits.json --out $D/continuous_fedavg_server

echo "== 6/6 event-level report (federated fedavg)"
$PY $S/gate3.py --cont $D/continuous_fedavg_server --cond art30 --extra-conds art160 --methods fedavg --primary fedavg
echo "reports: $D/continuous_central_art/gate3_report.txt  $D/continuous_fedavg_server/gate3_report.txt"
