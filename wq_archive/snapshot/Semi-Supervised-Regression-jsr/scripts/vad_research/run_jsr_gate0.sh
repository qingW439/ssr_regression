#!/bin/bash
# JSR Gate 0: label-free drift screen + gradient budget/conflict audit.
# No optimizer step, no pilot, no DEV/TEST.
# NOTE: the Supervisor holds /root/autodl-tmp/rankup_project/supervisor_gpu.lock;
#       per the Worker protocol we do NOT re-acquire it here.
set -u
R=${R:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}
PY=/root/autodl-tmp/rankup_project/envs/rankup/bin/python
cd "$R" || exit 1
mkdir -p outputs/jsr/logs
T0=$(date +%s)
$PY -u scripts/vad_research/sfcr_gate0.py --out-dir outputs/jsr/gate0 --device cuda \
  2>&1 | tee outputs/jsr/logs/jsr_gate0.log
rc=${PIPESTATUS[0]}
T1=$(date +%s)
echo "GATE0 exit=$rc seconds=$((T1-T0))"
if [ -s outputs/jsr/gate0/gate0.json ]; then
  $PY scripts/vad_research/append_history_jsr.py --phase gate0 \
    --gate0 outputs/jsr/gate0/gate0.json --gpu-seconds "$((T1-T0))" --exit-code "$rc" \
    --worktree "$R" --record-out outputs/jsr/gate0/history_record.json \
    --command "$PY -u scripts/vad_research/sfcr_gate0.py --out-dir outputs/jsr/gate0 --device cuda"
fi
exit $rc
