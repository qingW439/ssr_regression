#!/bin/bash
set -euo pipefail
A=/root/autodl-tmp/rankup_project
REPO=$A/ssr_regression
PY=$A/envs/rankup/bin/python
if [ -e "$A/m1_v2_final/SUPERVISOR_STOP" ]; then
  echo "MAINTENANCE: supervisor restart requires explicit release of stop marker" >&2
  exit 2
fi
mkdir -p "$A/m1_v2_final" "$A/locks"
if [ -f "$A/m1_v2_final/SUPERVISOR_STATE.json" ]; then
  PID=$($PY -c "import json;print(json.load(open('$A/m1_v2_final/SUPERVISOR_STATE.json')).get('supervisor_pid',''))" 2>/dev/null || true)
  if [ -n "${PID:-}" ] && kill -0 "$PID" 2>/dev/null; then
    echo "supervisor already running pid=$PID"; exit 0
  fi
fi
# Forward --budgets / --reset-state / --interval without rewriting them.
nohup setsid "$PY" "$REPO/tools/supervise_m1_v2.py" --interval 30 "$@" >> "$A/m1_v2_final/SUPERVISOR.log" 2>&1 < /dev/null &
echo "supervisor pid $!"
