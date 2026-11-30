#!/bin/bash
# Week-1 pipeline: VTUAD -> band rows -> simulated train/val -> station-held-out evaluation.
# Run from products/zindi_vessel_noise_2026/:  nohup bash code/run_week1.sh > work/run_week1.log 2>&1 &
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
LOCK=""   # optional wrapper that serialises heavy jobs; empty runs the commands directly
[ -f work/sa_windows.npz ] || nice -n 19 $PY code/sa_windows.py
[ -f work/vtuad_segments.npz ] || $LOCK nice -n 19 $PY code/vtuad_segments.py data/vtuad/wav work/vtuad_segments.npz
nice -n 19 $PY code/simulate.py work/vtuad_segments.npz
$LOCK nice -n 19 $PY code/evaluate.py --tag v1
$LOCK nice -n 19 $PY code/train_predict.py --model M1_gbm_all
echo "$(date '+%F %T') WEEK1_DONE"
