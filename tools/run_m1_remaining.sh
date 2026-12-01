#!/bin/bash
# Single serialized GPU driver for the remaining M1 formal work.
# Holds the global GPU lock for the whole run; no training config is changed.
set -u
REPO=/root/autodl-tmp/rankup_project/ssr_regression
PY=/root/autodl-tmp/rankup_project/envs/rankup/bin/python
A=/root/autodl-tmp/rankup_project
export SSR_ASSETS=$A
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p "$A/locks"
exec 8>"$A/locks/gpu0.lock"
flock 8
LOG=$A/m1_gpu_queue.log
FAILS=$A/m1_gpu_queue_failures.txt
log() { echo "[$(date '+%F %T')] $*" >> "$LOG"; }
fail() { log "FAIL $*"; echo "[$(date '+%F %T')] $*" >> "$FAILS"; FAILED=$((FAILED + 1)); }
status_run() {
  local b=$1 s=$2 f=$3 arm=$4 d=${5:-}
  if [ -n "$d" ]; then
    "$PY" "$REPO/tools/lb250_status.py" run --budget "$b" --protocol v1 --seed "$s" --fold "$f" --arm "$arm" --run-dir "$d" --quiet
  else
    "$PY" "$REPO/tools/lb250_status.py" run --budget "$b" --protocol v1 --seed "$s" --fold "$f" --arm "$arm" --quiet
  fi
}

run_student() {  # budget arm seed fold [run_dir]
  local b=$1 arm=$2 s=$3 f=$4 d=${5:-}
  local out=${d:-$A/m1_lb$b/students/${arm}_s${s}_f${f}}
  if status_run "$b" "$s" "$f" "$arm" "$d"; then log "SKIP $arm b$b s$s f$f"; return 0; fi
  rm -rf "$out"
  local logf=$A/m1_lb$b/students/${arm}_s${s}_f${f}.log
  [ -n "$d" ] && logf=$out.log
  local rc=0 t0=$(date +%s)
  case $arm in
    hs) "$PY" "$REPO/src/baselines/train_hist.py" --budget "$b" --protocol v1 --arm hs --seed "$s" --fold "$f" --out-dir "$out" > "$logf" 2>&1 || rc=$? ;;
    hdtm) "$PY" "$REPO/src/hdtm/train_hdt.py" --budget "$b" --protocol v1 --arm hdtm --seed "$s" --fold "$f" \
            --fused "$A/m1_lb$b/fused/B_s${s}_f${f}.npz" --out-dir "$out" > "$logf" 2>&1 || rc=$? ;;
    pce)
      if ! "$PY" "$REPO/tools/lb250_status.py" pce --budget "$b" --protocol v1 --seed "$s" --fold "$f" --quiet; then
        "$PY" "$REPO/src/hdtm/pretrain_vad_repr.py" --budget "$b" --protocol v1 --mode pce --seed "$s" --fold "$f" \
          --out "$A/m1_lb$b/pretrain/pce_s${s}_f${f}.pth" > "$A/m1_lb$b/pretrain/pce_s${s}_f${f}.log" 2>&1 || rc=$?
      fi
      if [ $rc -eq 0 ]; then
        "$PY" "$REPO/src/hdtm/train_hdt.py" --budget "$b" --protocol v1 --arm hdtm --seed "$s" --fold "$f" \
          --fused "$A/m1_lb$b/fused/B_s${s}_f${f}.npz" --encoder-init "$A/m1_lb$b/pretrain/pce_s${s}_f${f}.pth" \
          --out-dir "$out" > "$logf" 2>&1 || rc=$?
      fi ;;
    rankup3d)
      "$PY" "$REPO/scripts/vad_research/train_rankup3d_oof.py" --budget "$b" --protocol v1 --seed "$s" --fold "$f" --out "$out" > "$logf" 2>&1 || rc=$?
      d="" ;;
    *) fail "unknown arm $arm"; return 1 ;;
  esac
  if [ $rc -ne 0 ] || ! status_run "$b" "$s" "$f" "$arm" "$d"; then
    fail "$arm b$b s$s f$f rc=$rc"; return 1
  fi
  log "DONE $arm b$b s$s f$f $(( $(date +%s) - t0 ))s"
  return 0
}

run_rankup() {  # budget units
  local b=$1 units=$2
  for unit in $units; do
    set -- ${unit//:/ }
    local s=$1 f=$2 d=""
    [ "$b" = 500 ] && d=$A/m1_ablation/rankup_b500/rankup3d_s${s}_f${f}
    run_student "$b" rankup3d "$s" "$f" "$d" || true
  done
}

FAILED=0
{
  log "=== M1 GPU QUEUE START pid=$$"
  # 0) make sure the 250 student grid is complete (three arms, 15 units)
  for unit in "0:0" "0:1" "0:2" "0:3" "0:4" "1:0" "1:1" "1:2" "1:3" "1:4" "2:0" "2:1" "2:2" "2:3" "2:4"; do
    set -- ${unit//:/ }
    for arm in hdtm hs pce; do
      "$PY" "$REPO/tools/lb250_status.py" fused --budget 250 --protocol v1 --seed "$1" --fold "$2" --quiet || { fail "250 fused invalid s$1 f$2"; continue; }
      run_student 250 "$arm" "$1" "$2" || true
    done
  done
  log "=== 250 students done"
  # 1) complete the 250 RankUp grid
  run_rankup 250 "0:0 0:1 0:2 0:3 0:4 1:0 1:1 1:2 1:3 1:4 2:0 2:1 2:2 2:3 2:4"
  log "=== 250 rankup done"
  # 2) complete the 1000 student grid
  for unit in "0:0" "0:1" "0:2" "0:3" "0:4" "1:0" "1:1" "1:2" "1:3" "1:4" "2:0" "2:1" "2:2" "2:3" "2:4"; do
    set -- ${unit//:/ }
    for arm in hdtm hs pce; do
      "$PY" "$REPO/tools/lb250_status.py" fused --budget 1000 --protocol v1 --seed "$1" --fold "$2" --quiet || { fail "1000 fused invalid s$1 f$2"; continue; }
      run_student 1000 "$arm" "$1" "$2" || true
    done
  done
  log "=== 1000 students done"
  # 3) 1000 RankUp dev3 (adaptation, reported separately)
  run_rankup 1000 "0:1 1:2 2:3"
  # 4) 500 RankUp adaptation dev3 (same adaptation across budgets)
  run_rankup 500 "0:1 1:2 2:3"
  if [ $FAILED -eq 0 ]; then log "=== M1 GPU QUEUE DONE ok=true"; echo ok=true > "$A/m1_gpu_queue.done"
  else log "=== M1 GPU QUEUE DONE ok=false failures=$FAILED"; echo "ok=false failures=$FAILED" > "$A/m1_gpu_queue.done"; fi
} >> "$LOG" 2>&1
exit $([ $FAILED -eq 0 ] && echo 0 || echo 1)
