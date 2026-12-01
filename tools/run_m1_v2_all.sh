#!/bin/bash
# Unified M1 V2 entrypoint. Requires --execute --resume --no-prompt.
set -euo pipefail
REPO=/root/autodl-tmp/rankup_project/ssr_regression
PY=/root/autodl-tmp/rankup_project/envs/rankup/bin/python
export SSR_ASSETS=/root/autodl-tmp/rankup_project
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MALLOC_ARENA_MAX=1
exec "$PY" "$REPO/tools/run_m1_v2_all.py" "$@"
