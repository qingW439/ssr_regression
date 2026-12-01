#!/bin/bash
# Resume the frozen v2 plan only when a real CUDA device is available.
set -euo pipefail
REPO=/root/autodl-tmp/rankup_project/ssr_regression
PY=/root/autodl-tmp/rankup_project/envs/rankup/bin/python
export SSR_ASSETS=/root/autodl-tmp/rankup_project
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MALLOC_ARENA_MAX=1
if [ ! -e /dev/nvidia0 ] || ! "$PY" -c 'import torch; assert torch.cuda.is_available()'; then
  echo 'BLOCKED: no CUDA device; no GPU experiment was started' >&2
  exit 2
fi
if ! "$PY" -c "import sys; sys.path.insert(0, '$REPO/src/hdtm'); from initialization import resolve_init; resolve_init('uvr_v2','v2')"; then
  "$PY" "$REPO/tools/train_uvr_v2.py"
fi
"$PY" -c "import sys; sys.path.insert(0, '$REPO/src/hdtm'); from initialization import resolve_init; resolve_init('uvr_v2','v2')"
bash "$REPO/tools/run_v2_smoke.sh"
bash "$REPO/tools/run_v2_500_matched.sh"
