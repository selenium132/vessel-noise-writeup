#!/bin/bash
# Week-1 part c: cross-fitted relative activity map on real SA windows (after run_week1b.sh).
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
LOCK=""
until grep -q WEEK1B_DONE work/run_week1b.log; do sleep 30; done
nice -n 19 $PY code/real_map.py --sim _v2 --model M1_gbm_all
echo "$(date '+%F %T') WEEK1C_DONE"
