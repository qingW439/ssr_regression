#!/bin/bash
# RankUp-3D matched OOF control on the LB250 dev units.
set -u
REPO=/root/autodl-tmp/rankup_project/ssr_regression
PY=/root/autodl-tmp/rankup_project/envs/rankup/bin/python
A=/root/autodl-tmp/rankup_project
export SSR_ASSETS=$A
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
RUN=$A/m1_lb250
LOG=$RUN/rankup_queue.log
UNITS="0:1 1:2 2:3"
log() { echo "[$(date '+%F %T')] $*" >> "$LOG"; }

{
  log "=== RANKUP LB250 QUEUE START pid=$$"
  for unit in $UNITS; do
    set -- ${unit//:/ }
    s=$1; f=$2
    out=$RUN/students/rankup3d_s${s}_f${f}
    if [ -f "$out/result.json" ]; then log "SKIP rankup3d s$s f$f"; continue; fi
    t0=$(date +%s)
    "$PY" "$REPO/scripts/vad_research/train_rankup3d_oof.py" --budget 250 --seed "$s" --fold "$f" \
      --out "$out" > "$RUN/students/rankup3d_s${s}_f${f}.log" 2>&1
    rc=$?
    if [ $rc -ne 0 ]; then log "FAIL rankup3d s$s f$f rc=$rc"; continue; fi
    log "DONE rankup3d s$s f$f $(( $(date +%s) - t0 ))s"
  done
  log "=== RANKUP LB250 QUEUE DONE"
} >> "$LOG" 2>&1
