#!/bin/bash
# M1_LB250 dev queue: 12 Gaussian teachers -> fusion -> H-S / HDT-M / P-CE students
# Dev units: s0f1, s1f2, s2f3.  Resumable; never writes to the 500-label namespace.
set -u
GLOBAL_ASSETS=${SSR_ASSETS:-/root/autodl-tmp/rankup_project}
mkdir -p "$GLOBAL_ASSETS/locks"
exec 8>"$GLOBAL_ASSETS/locks/gpu0.lock"
flock 8
REPO=/root/autodl-tmp/rankup_project/ssr_regression
PY=/root/autodl-tmp/rankup_project/envs/rankup/bin/python
A=/root/autodl-tmp/rankup_project
export SSR_ASSETS=$A
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
RUN=$A/m1_lb250
mkdir -p "$RUN/teachers" "$RUN/fused" "$RUN/pretrain" "$RUN/students"
LOG=$RUN/dev_queue.log
UNITS="0:1 1:2 2:3"
log() { echo "[$(date '+%F %T')] $*" >> "$LOG"; }

verify_teacher() {
  "$PY" "$REPO/tools/check_teacher_cache.py" "$1" "$2" --teacher "$3" --budget 250 --protocol v1 >/dev/null 2>&1
}

run_teacher() {
  local s=$1 f=$2 j=$3
  local out=$RUN/teachers/B_s${s}_f${f}_j${j}.npz
  if [ -f "$out" ] && verify_teacher "$s" "$f" "$j"; then log "SKIP teacher s$s f$f j$j"; return 0; fi
  local t0=$(date +%s)
  "$PY" "$REPO/src/hdtm/train_teacher_hist.py" --budget 250 --protocol v1 --seed "$s" --fold "$f" --j "$j" \
    --out "$out" > "$RUN/teachers/B_s${s}_f${f}_j${j}.log" 2>&1
  local rc=$?
  if [ $rc -ne 0 ]; then log "FAIL teacher s$s f$f j$j rc=$rc"; return 1; fi
  if ! verify_teacher "$s" "$f" "$j"; then log "INVALID teacher s$s f$f j$j"; return 1; fi
  log "DONE teacher s$s f$f j$j $(( $(date +%s) - t0 ))s"
}

run_fusion() {
  local s=$1 f=$2
  local out=$RUN/fused/B_s${s}_f${f}.npz
  if [ -f "$out" ] && "$PY" "$REPO/tools/check_teacher_cache.py" "$s" "$f" --fused --budget 250 --protocol v1 >/dev/null 2>&1; then
    log "SKIP fused s$s f$f"; return 0
  fi
  local t0=$(date +%s)
  "$PY" "$REPO/src/hdtm/make_fused_fold.py" --budget 250 --protocol v1 --seed "$s" --fold "$f" \
    > "$RUN/fused/B_s${s}_f${f}.log" 2>&1
  local rc=$?
  if [ $rc -ne 0 ]; then log "FAIL fused s$s f$f rc=$rc"; return 1; fi
  if ! "$PY" "$REPO/tools/check_teacher_cache.py" "$s" "$f" --fused --budget 250 --protocol v1 >/dev/null 2>&1; then
    log "INVALID fused s$s f$f"; return 1
  fi
  log "DONE fused s$s f$f $(( $(date +%s) - t0 ))s"
}

run_hs() {
  local s=$1 f=$2 out=$RUN/students/hs_s${s}_f${f}
  if [ -f "$out/result.json" ]; then log "SKIP hs s$s f$f"; return 0; fi
  local t0=$(date +%s)
  "$PY" "$REPO/src/baselines/train_hist.py" --budget 250 --protocol v1 --arm hs --seed "$s" --fold "$f" \
    --out-dir "$out" > "$RUN/students/hs_s${s}_f${f}.log" 2>&1
  local rc=$?
  [ $rc -ne 0 ] && { log "FAIL hs s$s f$f rc=$rc"; return 1; }
  log "DONE hs s$s f$f $(( $(date +%s) - t0 ))s"
}

run_hdtm() {
  local s=$1 f=$2 out=$RUN/students/hdtm_s${s}_f${f}
  if [ -f "$out/result.json" ]; then log "SKIP hdtm s$s f$f"; return 0; fi
  local t0=$(date +%s)
  "$PY" "$REPO/src/hdtm/train_hdt.py" --budget 250 --protocol v1 --arm hdtm --seed "$s" --fold "$f" \
    --fused "$RUN/fused/B_s${s}_f${f}.npz" --out-dir "$out" > "$RUN/students/hdtm_s${s}_f${f}.log" 2>&1
  local rc=$?
  [ $rc -ne 0 ] && { log "FAIL hdtm s$s f$f rc=$rc"; return 1; }
  log "DONE hdtm s$s f$f $(( $(date +%s) - t0 ))s"
}

run_pce() {
  local s=$1 f=$2
  local ckpt=$RUN/pretrain/pce_s${s}_f${f}.pth
  if [ ! -f "$ckpt" ]; then
    local t0=$(date +%s)
    "$PY" "$REPO/src/hdtm/pretrain_vad_repr.py" --budget 250 --protocol v1 --mode pce --seed "$s" --fold "$f" \
      --out "$ckpt" > "$RUN/pretrain/pce_s${s}_f${f}.log" 2>&1
    local rc=$?
    [ $rc -ne 0 ] && { log "FAIL pretrain s$s f$f rc=$rc"; return 1; }
    log "DONE pretrain s$s f$f $(( $(date +%s) - t0 ))s"
  fi
  local out=$RUN/students/pce_s${s}_f${f}
  if [ -f "$out/result.json" ]; then log "SKIP pce s$s f$f"; return 0; fi
  local t0=$(date +%s)
  "$PY" "$REPO/src/hdtm/train_hdt.py" --budget 250 --protocol v1 --arm hdtm --seed "$s" --fold "$f" \
    --fused "$RUN/fused/B_s${s}_f${f}.npz" --encoder-init "$ckpt" --out-dir "$out" \
    > "$RUN/students/pce_s${s}_f${f}.log" 2>&1
  local rc=$?
  [ $rc -ne 0 ] && { log "FAIL pce s$s f$f rc=$rc"; return 1; }
  log "DONE pce s$s f$f $(( $(date +%s) - t0 ))s"
}

{
  log "=== LB250 DEV QUEUE START pid=$$"
  for unit in $UNITS; do
    set -- ${unit//:/ }
    s=$1; f=$2
    for j in 0 1 2 3; do run_teacher "$s" "$f" "$j" || log "TEACHER FAILED s$s f$f j$j"; done
    run_fusion "$s" "$f" || log "FUSION FAILED s$s f$f"
  done
  log "=== TEACHERS+FUSION PHASE DONE"
  for unit in $UNITS; do
    set -- ${unit//:/ }
    s=$1; f=$2
    run_hs "$s" "$f" || log "HS FAILED s$s f$f"
    run_hdtm "$s" "$f" || log "HDTM FAILED s$s f$f"
    run_pce "$s" "$f" || log "PCE FAILED s$s f$f"
  done
  log "=== LB250 DEV QUEUE DONE"
} >> "$LOG" 2>&1
