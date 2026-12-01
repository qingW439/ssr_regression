#!/bin/bash
# Minimal matched ablation: HDT-M with a single teacher (j0) vs the 4-teacher fusion.
# 500-label dev3 units; identical student/init/data/steps; only the fused target changes.
set -u
GLOBAL_ASSETS=${SSR_ASSETS:-/root/autodl-tmp/rankup_project}
mkdir -p "$GLOBAL_ASSETS/locks"
exec 8>"$GLOBAL_ASSETS/locks/gpu0.lock"
flock 8
REPO=/root/autodl-tmp/rankup_project/ssr_regression
PY=/root/autodl-tmp/rankup_project/envs/rankup/bin/python
A=/root/autodl-tmp/rankup_project
export SSR_ASSETS=$A
RUN=$A/m1_ablation
mkdir -p "$RUN/fused_single" "$RUN/runs" "$RUN/locks"
LOG=$RUN/single_teacher.log
exec 9>"$RUN/locks/single.lock"
if ! flock -n 9; then echo "single-teacher ablation already running"; exit 3; fi
log() { echo "[$(date '+%F %T')] $*" >> "$LOG"; }
FAILED=0
{
  log "=== SINGLE-TEACHER ABLATION START pid=$$"
  for unit in "0 1" "1 2" "2 3"; do
    set -- $unit; s=$1; f=$2
    fused=$RUN/fused_single/B_s${s}_f${f}_j0.npz
    out=$RUN/runs/hdtm_single_s${s}_f${f}
    if [ ! -f "$fused" ]; then
      "$PY" "$REPO/tools/make_single_teacher_fused.py" --budget 500 --protocol v1 --seed "$s" --fold "$f" --j 0 --out "$fused" \
        >> "$LOG" 2>&1 || { log "FAIL fused s$s f$f"; FAILED=$((FAILED+1)); continue; }
    fi
    if "$PY" "$REPO/tools/lb250_status.py" run --budget 500 --protocol v1 --seed "$s" --fold "$f" --arm hdtm --run-dir "$out" --quiet; then
      log "SKIP hdtm-single s$s f$f"; continue
    fi
    rm -rf "$out"
    t0=$(date +%s)
    "$PY" "$REPO/src/hdtm/train_hdt.py" --budget 500 --protocol v1 --arm hdtm --seed "$s" --fold "$f" \
      --fused "$fused" --out-dir "$out" > "$RUN/runs/hdtm_single_s${s}_f${f}.log" 2>&1
    rc=$?
    if [ $rc -ne 0 ] || ! "$PY" "$REPO/tools/lb250_status.py" run --budget 500 --protocol v1 --seed "$s" --fold "$f" --arm hdtm --run-dir "$out" --quiet; then
      log "FAIL hdtm-single s$s f$f rc=$rc"; FAILED=$((FAILED+1))
    else
      log "DONE hdtm-single s$s f$f $(( $(date +%s) - t0 ))s"
    fi
  done
  log "=== SINGLE-TEACHER ABLATION DONE failed=$FAILED"
} >> "$LOG" 2>&1
exit $([ $FAILED -eq 0 ] && echo 0 || echo 1)
