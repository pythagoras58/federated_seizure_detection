#!/usr/bin/env bash
# Analyses requested by the fifth internal review (10 Dec 2026; secondary, plan in docs/08 section 9).
# No new inference: 8-indicator quality score and budget-sweep curves on the existing B6 inference.
# Report: $D/continuous/gate3_review3_report.txt (earlier reports untouched).
# Run from ~/tfei inside tmux:  bash code/scripts/run_review3_all.sh
set -euo pipefail
T=${T:-$HOME/tfei}
PY=$T/env/bin/python
S=$T/code/scripts
D=$T/data
RAW=$D/chbmit-1.0.0/chb-mit-scalp-eeg-database-1.0.0
W=${WORKERS:-16}
for f in "$D/processed/manifest.csv" "$D/processed_art30/manifest.csv" "$D/processed_art160/manifest.csv" \
         "$D/processed_heldout30/manifest.csv" "$D/continuous/clean" "$D/continuous/review_cache" "$RAW/RECORDS"; do
  [ -e "$f" ] || { echo "missing $f (nothing run)"; exit 1; }
done
[ -e "$D/continuous/gate3_review3_report.txt" ] && { echo "report exists; move it first (nothing run)"; exit 1; }
mkdir -p $D/continuous/logs
$PY $S/gate3_review.py --cont $D/continuous --raw $RAW --workers $W --extended2 --report gate3_review3_report.txt \
  --cond clean=$D/processed \
  --cond art30=$D/processed_art30:standard:0.3:4242 \
  --cond art160=$D/processed_art160:standard:1.6:4242 \
  --cond heldout30=$D/processed_heldout30:heldout:0.3:5252 2>&1 | tee $D/continuous/logs/review3_$(date +%Y%m%d-%H%M%S).log
echo "report: $D/continuous/gate3_review3_report.txt"
