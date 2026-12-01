#!/bin/bash
set -euo pipefail
A=/root/autodl-tmp/rankup_project
mkdir -p "$A/m1_v2_final"
touch "$A/m1_v2_final/SUPERVISOR_STOP"
PID=$(/root/autodl-tmp/rankup_project/envs/rankup/bin/python -c "import json;print(json.load(open('$A/m1_v2_final/SUPERVISOR_STATE.json')).get('supervisor_pid',''))" 2>/dev/null || true)
if [ -n "${PID:-}" ] && kill -0 "$PID" 2>/dev/null; then kill "$PID"; echo "sent TERM to $PID"; else echo "no live supervisor"; fi
