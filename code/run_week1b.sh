#!/bin/bash
# Week-1 part b: simulator realism check (v1 hard-edged passages vs v2 smooth envelopes), prior sensitivity, figures.
# Run from products/zindi_vessel_noise_2026/ after run_week1.sh:  nohup bash code/run_week1b.sh > work/run_week1b.log 2>&1 &
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
LOCK=""
until grep -q WEEK1_DONE work/run_week1.log; do sleep 30; done
[ -f work/sim_val_v2.npz ] || nice -n 19 $PY code/simulate.py work/vtuad_segments.npz --v2
M="M1_gbm_all,M1_minus_temporal,M1_minus_excess,M2_gbm_all_plus_cells"
nice -n 19 $PY code/evaluate.py --tag v1on2 --train-sim "" --val-sim _v2 --models M1_gbm_all,M2_gbm_all_plus_cells
nice -n 19 $PY code/evaluate.py --tag v2 --train-sim _v2 --val-sim _v2 --models $M
nice -n 19 $PY code/evaluate.py --tag v2on1 --train-sim _v2 --val-sim "" --models M1_gbm_all,M2_gbm_all_plus_cells
for t in v1 v2 v1on2; do nice -n 19 $PY code/sensitivity.py --tag $t; done
nice -n 19 $PY code/figures.py --tag v1 --model M1_gbm_all
echo "$(date '+%F %T') WEEK1B_DONE"
