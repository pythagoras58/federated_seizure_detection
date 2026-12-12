#!/usr/bin/env bash
# Analyses requested by the second internal review (9 Dec 2026; secondary, plan in docs/08 section 8).
#   1/3 extended review arms on the existing B6 inference (no new inference):
#       frequency-aware hard rejection, time-matched uncertainty gate, chance-level sensitivity,
#       FA at fixed sensitivity -> continuous/gate3_review2_report.txt (first report untouched)
#   2/3 continuous inference of the Gate 2 clean-client FedAvg models (control run, trained on the PC)
#   3/3 event-level report for them (same rules as Gate 3)
# Needs the control runs copied to $D/gate2_control/main/ (see the upload command).
# Logged and resumable; run from ~/tfei inside tmux:  bash code/scripts/run_review2_all.sh
set -euo pipefail
T=${T:-$HOME/tfei}
PY=$T/env/bin/python
S=$T/code/scripts
D=$T/data
RAW=$D/chbmit-1.0.0/chb-mit-scalp-eeg-database-1.0.0
W=${WORKERS:-16}
for f in "$D/processed/manifest.csv" "$D/processed_art30/manifest.csv" "$D/processed_art160/manifest.csv" \
         "$D/processed_heldout30/manifest.csv" "$D/continuous/clean" "$D/continuous/heldout30" \
         "$D/continuous/review_cache" "$D/gate2_control/main/fedavg_f0_s0" "$RAW/RECORDS"; do
  [ -e "$f" ] || { echo "missing $f (nothing run)"; exit 1; }
done
n=$(ls -d $D/gate2_control/main/fedavg_f*_s* | wc -l)
[ "$n" -eq 18 ] || { echo "expected 18 control runs in $D/gate2_control/main, found $n (nothing run)"; exit 1; }

echo "== 1/3 extended review analyses (B6)"
$PY $S/gate3_review.py --cont $D/continuous --raw $RAW --workers $W --extended --report gate3_review2_report.txt \
  --cond clean=$D/processed \
  --cond art30=$D/processed_art30:standard:0.3:4242 \
  --cond art160=$D/processed_art160:standard:1.6:4242 \
  --cond heldout30=$D/processed_heldout30:heldout:0.3:5252

echo "== 2/3 continuous inference: FedAvg trained on clean clients (Gate 2 control)"
$PY $S/infer_continuous.py --gate-root $D/gate2_control --methods fedavg --lap-samples 0 \
  --cond clean=$D/processed --cond art30=$D/processed_art30 --cond art160=$D/processed_art160 \
  --raw $RAW --splits $D/splits/splits.json --out $D/continuous_fedclean

echo "== 3/3 event-level report (clean-client FedAvg)"
$PY $S/gate3.py --cont $D/continuous_fedclean --cond art30 --extra-conds art160 --methods fedavg --primary fedavg
echo "reports: $D/continuous/gate3_review2_report.txt  $D/continuous_fedclean/gate3_report.txt"
