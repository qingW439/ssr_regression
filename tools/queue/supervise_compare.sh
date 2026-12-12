#!/usr/bin/env bash
# Compatibility entry point. The queue owns validation, locking and exit status.
set -u
cd /root/autodl-tmp/rankup_project/04_Shared/repositories/wq_m1 || exit 70
LOG=/root/autodl-tmp/rankup_project/matched/logs_250_1000/queue.log
mkdir -p "$(dirname "$LOG")" || exit 70
exec bash tools/queue/run_compare_250_1000.sh >> "$LOG" 2>&1
