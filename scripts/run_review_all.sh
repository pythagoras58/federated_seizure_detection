#!/usr/bin/env bash
# Analyses requested by the internal review (9 Dec 2026; secondary, after Gate 3). B6 (fisher) runs only.
#   1/3 held-out artifact family on the test recordings (types the quality score was not designed for)
#   2/3 continuous inference of the B6 models on it (no Laplace samples: not needed here)
#   3/3 gated-time accounting, hard-rejection baseline, per-artifact-type breakdown, bootstrap CIs
# Logged and resumable; run from ~/tfei inside tmux:  bash code/scripts/run_review_all.sh
set -euo pipefail
T=${T:-$HOME/tfei}
PY=$T/env/bin/python
S=$T/code/scripts
D=$T/data
RAW=$D/chbmit-1.0.0/chb-mit-scalp-eeg-database-1.0.0
W=${WORKERS:-16}
for f in "$D/processed/manifest.csv" "$D/processed_art30/manifest.csv" "$D/processed_art160/manifest.csv" \
         "$D/continuous/clean" "$D/continuous/art30" "$D/continuous/art160" "$RAW/RECORDS"; do
  [ -e "$f" ] || { echo "missing $f (nothing run)"; exit 1; }
done

echo "== 1/3 held-out artifact family (~26% of time, seed 5252)"
$PY $S/build_corrupted_processed.py --raw $RAW --processed $D/processed --out $D/processed_heldout30 \
  --family heldout --time-frac 0.3 --seed 5252 --workers $W

echo "== 2/3 continuous inference of B6 on the held-out family"
$PY $S/infer_continuous.py --gate-root $D/gate2 --methods fisher --lap-samples 0 \
  --cond clean=$D/processed --cond heldout30=$D/processed_heldout30 \
  --raw $RAW --splits $D/splits/splits.json --out $D/continuous

echo "== 3/3 review analyses"
$PY $S/gate3_review.py --cont $D/continuous --raw $RAW --workers $W \
  --cond clean=$D/processed \
  --cond art30=$D/processed_art30:standard:0.3:4242 \
  --cond art160=$D/processed_art160:standard:1.6:4242 \
  --cond heldout30=$D/processed_heldout30:heldout:0.3:5252
echo "report: $D/continuous/gate3_review_report.txt"
