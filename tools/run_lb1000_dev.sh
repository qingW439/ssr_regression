#!/bin/bash
# LB1000 dev3 queue: 12 Gaussian teachers -> fusion -> H-S / HDT-M / P-CE.
# Strict status validation and failure isolation; 5394-ID frozen pool; 338-step P-CE.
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
RUN=$A/m1_lb1000
mkdir -p "$RUN/teachers" "$RUN/fused" "$RUN/pretrain" "$RUN/students" "$RUN/locks"
LOG=$RUN/dev_queue.log
FAILS=$RUN/dev_failures.txt
exec 9>"$RUN/locks/dev.lock"
if ! flock -n 9; then echo "lb1000 dev queue already running"; exit 3; fi
log() { echo "[$(date '+%F %T')] $*" >> "$LOG"; }
check() { "$PY" "$REPO/tools/lb250_status.py" "$@" --budget 1000 --protocol v1 --quiet; }
status_teacher() { check teacher --seed "$1" --fold "$2" --j "$3"; }
status_fused() { check fused --seed "$1" --fold "$2"; }
status_pce() { check pce --seed "$1" --fold "$2"; }
status_run() { check run --seed "$1" --fold "$2" --arm "$3"; }
FAILED=0

run_teacher() {
  local s=$1 f=$2 j=$3 out=$RUN/teachers/B_s${s}_f${f}_j${j}.npz
  if status_teacher "$s" "$f" "$j"; then log "SKIP teacher s$s f$f j$j"; return 0; fi
  local t0=$(date +%s)
  "$PY" "$REPO/src/hdtm/train_teacher_hist.py" --budget 1000 --protocol v1 --seed "$s" --fold "$f" --j "$j" --out "$out" \
    > "$RUN/teachers/B_s${s}_f${f}_j${j}.log" 2>&1
  local rc=$?
  if [ $rc -ne 0 ] || ! status_teacher "$s" "$f" "$j"; then
    log "FAIL teacher s$s f$f j$j rc=$rc"; echo "teacher s$s f$f j$j rc=$rc" >> "$FAILS"; FAILED=$((FAILED+1)); return 1
  fi
  log "DONE teacher s$s f$f j$j $(( $(date +%s) - t0 ))s"; return 0
}

run_fusion() {
  local s=$1 f=$2
  if status_fused "$s" "$f"; then log "SKIP fused s$s f$f"; return 0; fi
  "$PY" "$REPO/src/hdtm/make_fused_fold.py" --budget 1000 --protocol v1 --seed "$s" --fold "$f" > "$RUN/fused/B_s${s}_f${f}.log" 2>&1
  local rc=$?
  if [ $rc -ne 0 ] || ! status_fused "$s" "$f"; then
    log "FAIL fused s$s f$f rc=$rc"; echo "fused s$s f$f rc=$rc" >> "$FAILS"; FAILED=$((FAILED+1)); return 1
  fi
  log "DONE fused s$s f$f"; return 0
}

run_model() {
  local arm=$1 s=$2 f=$3 out=$RUN/students/${arm}_s${s}_f${f}
  if status_run "$s" "$f" "$arm"; then log "SKIP $arm s$s f$f"; return 0; fi
  rm -rf "$out"
  local rc=0 t0=$(date +%s)
  case $arm in
    hs) "$PY" "$REPO/src/baselines/train_hist.py" --budget 1000 --protocol v1 --arm hs --seed "$s" --fold "$f" --out-dir "$out" \
          > "$RUN/students/${arm}_s${s}_f${f}.log" 2>&1 || rc=$? ;;
    hdtm) "$PY" "$REPO/src/hdtm/train_hdt.py" --budget 1000 --protocol v1 --arm hdtm --seed "$s" --fold "$f" \
          --fused "$RUN/fused/B_s${s}_f${f}.npz" --out-dir "$out" > "$RUN/students/${arm}_s${s}_f${f}.log" 2>&1 || rc=$? ;;
    pce)
      if ! status_pce "$s" "$f"; then
        "$PY" "$REPO/src/hdtm/pretrain_vad_repr.py" --budget 1000 --protocol v1 --mode pce --seed "$s" --fold "$f" \
          --out "$RUN/pretrain/pce_s${s}_f${f}.pth" > "$RUN/pretrain/pce_s${s}_f${f}.log" 2>&1 || rc=$?
      fi
      if [ $rc -eq 0 ]; then
        "$PY" "$REPO/src/hdtm/train_hdt.py" --budget 1000 --protocol v1 --arm hdtm --seed "$s" --fold "$f" \
          --fused "$RUN/fused/B_s${s}_f${f}.npz" --encoder-init "$RUN/pretrain/pce_s${s}_f${f}.pth" \
          --out-dir "$out" > "$RUN/students/${arm}_s${s}_f${f}.log" 2>&1 || rc=$?
      fi ;;
    rankup3d) "$PY" "$REPO/scripts/vad_research/train_rankup3d_oof.py" --budget 1000 --protocol v1 --seed "$s" --fold "$f" --out "$out" \
          > "$RUN/students/${arm}_s${s}_f${f}.log" 2>&1 || rc=$? ;;
    *) log "unknown arm $arm"; return 1 ;;
  esac
  if [ $rc -ne 0 ] || ! status_run "$s" "$f" "$arm"; then
    log "FAIL $arm s$s f$f rc=$rc"; echo "$arm s$s f$f rc=$rc" >> "$FAILS"; FAILED=$((FAILED+1)); return 1
  fi
  log "DONE $arm s$s f$f $(( $(date +%s) - t0 ))s"; return 0
}

{
  log "=== LB1000 DEV QUEUE START pid=$$"
  for unit in "0 1" "1 2" "2 3"; do
    set -- $unit; s=$1; f=$2; ok=1
    for j in 0 1 2 3; do run_teacher "$s" "$f" "$j" || ok=0; done
    if [ $ok -eq 1 ]; then run_fusion "$s" "$f" || ok=0; fi
    if [ $ok -eq 0 ]; then log "UNIT s$s f$f incomplete: students skipped"; fi
  done
  log "=== TEACHERS+FUSION DONE failed=$FAILED"
  for unit in "0 1" "1 2" "2 3"; do
    set -- $unit; s=$1; f=$2
    if ! status_fused "$s" "$f"; then log "students skipped s$s f$f: fused invalid"; continue; fi
    for arm in hdtm hs pce rankup3d; do run_model "$arm" "$s" "$f" || true; done
  done
  log "=== LB1000 DEV QUEUE DONE failed=$FAILED"
} >> "$LOG" 2>&1
exit $([ $FAILED -eq 0 ] && echo 0 || echo 1)
