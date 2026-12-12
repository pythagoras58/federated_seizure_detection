#!/usr/bin/env bash
# Gate 3, end to end on the server. Every step is logged (run.json + run.log in its output
# folder) and resumable: rerun the same command after an interruption.
#   bash code/scripts/run_gate3_all.sh            (from ~/tfei, inside tmux)
set -euo pipefail
T=${T:-$HOME/tfei}
PY=$T/env/bin/python
S=$T/code/scripts
D=$T/data
RAW=$D/chbmit-1.0.0/chb-mit-scalp-eeg-database-1.0.0
W=${WORKERS:-16}

for f in "$D/processed/manifest.csv" "$RAW/RECORDS" "$D/splits/splits.json" "$D/gate2/main"; do
  [ -e "$f" ] || { echo "missing $f (nothing run)"; exit 1; }
done

for f in "$D"/gate2/main/fisher_*; do
  ls "$f"/logs/*/best_global.pt >/dev/null 2>&1 || { echo "no best_global.pt in $f (upload gate2/main from the PC)"; exit 1; }
done

echo "== 1/4 test-time corrupted recordings (~26% and ~80% of time)"
$PY $S/build_corrupted_processed.py --raw $RAW --processed $D/processed --out $D/processed_art30 --time-frac 0.3 --workers $W
$PY $S/build_corrupted_processed.py --raw $RAW --processed $D/processed --out $D/processed_art160 --time-frac 1.6 --workers $W

COND="--cond clean=$D/processed --cond art30=$D/processed_art30 --cond art160=$D/processed_art160"
echo "== 2/4 continuous inference, primary method first (B6 = fisher)"
$PY $S/infer_continuous.py --gate-root $D/gate2 --methods fisher $COND \
  --raw $RAW --splits $D/splits/splits.json --out $D/continuous
echo "== 3/4 Gate 3 on B6 (primary result available here)"
$PY $S/gate3.py --cont $D/continuous --cond art30 --extra-conds art160 --methods fisher

echo "== 4/4 secondary methods (fedavg, qtla), then the full report"
$PY $S/infer_continuous.py --gate-root $D/gate2 --methods fedavg qtla $COND \
  --raw $RAW --splits $D/splits/splits.json --out $D/continuous
$PY $S/gate3.py --cont $D/continuous --cond art30 --extra-conds art160
echo "report: $D/continuous/gate3_report.txt"

