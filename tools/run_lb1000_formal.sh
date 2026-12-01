#!/bin/bash
# LB1000 formal 15-fold queue with strict resume validation and failure isolation.
#
# Usage:
#   MODELS="hdtm hs pce rankup3d" UNITS="all" bash tools/run_lb250_formal.sh
#   MODELS="hdtm" UNITS="0:1 1:2" bash tools/run_lb250_formal.sh
#
# A unit is skipped only if tools/lb250_status.py validates the *complete*
# artifact (IDs, budget, hashes, shapes, finiteness, metrics/OOF consistency).
# Teachers are fused only after all four validate; students start only after the
# fused cache validates.  Failures are recorded per unit and make the queue exit
# non-zero; the final marker never means "all experiments succeeded".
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
LOG=$RUN/formal_queue.log
STATUS=$RUN/formal_status.tsv
FAILS=$RUN/formal_failures.txt
MODELS=${MODELS:-hdtm}
UNITS=${UNITS:-all}
exec 9>"$RUN/locks/formal.lock"
if ! flock -n 9; then echo "another formal queue is running"; exit 3; fi

log() { echo "[$(date '+%F %T')] $*" >> "$LOG"; }
record() { echo -e "$(date '+%F %T')\t$1\t$2\t$3\t$4" >> "$STATUS"; }
fail() { log "FAIL $*"; echo "[$(date '+%F %T')] $*" >> "$FAILS"; FAILED=$((FAILED + 1)); }

if [ "$UNITS" = all ]; then
  UNIT_LIST=""
  for s in 0 1 2; do for f in 0 1 2 3 4; do UNIT_LIST="$UNIT_LIST $s:$f"; done; done
else
  UNIT_LIST=$UNITS
fi

check() { "$PY" "$REPO/tools/lb250_status.py" "$@" --budget 1000 --protocol v1 --quiet; }

status_teacher() { check teacher --seed "$1" --fold "$2" --j "$3"; }
status_fused()   { check fused --seed "$1" --fold "$2"; }
status_pce()     { check pce --seed "$1" --fold "$2"; }
status_run()     { check run --seed "$1" --fold "$2" --arm "$3"; }

run_teacher() {
  local s=$1 f=$2 j=$3 out=$RUN/teachers/B_s${s}_f${f}_j${j}.npz
  if status_teacher "$s" "$f" "$j"; then record teacher "s${s}f${f}" "j${j}" SKIP_VALID; return 0; fi
  local t0=$(date +%s)
  "$PY" "$REPO/src/hdtm/train_teacher_hist.py" --budget 1000 --protocol v1 --seed "$s" --fold "$f" --j "$j" --out "$out" \
    > "$RUN/teachers/B_s${s}_f${f}_j${j}.log" 2>&1
  local rc=$?
  if [ $rc -ne 0 ] || ! status_teacher "$s" "$f" "$j"; then
    record teacher "s${s}f${f}" "j${j}" FAILED
    fail "teacher s$s f$f j$j rc=$rc"
    return 1
  fi
  record teacher "s${s}f${f}" "j${j}" DONE
  log "DONE teacher s$s f$f j$j $(( $(date +%s) - t0 ))s"
  return 0
}

run_fusion() {
  local s=$1 f=$2
  if status_fused "$s" "$f"; then record fused "s${s}f${f}" - SKIP_VALID; return 0; fi
  local t0=$(date +%s)
  "$PY" "$REPO/src/hdtm/make_fused_fold.py" --budget 1000 --protocol v1 --seed "$s" --fold "$f" \
    > "$RUN/fused/B_s${s}_f${f}.log" 2>&1
  local rc=$?
  if [ $rc -ne 0 ] || ! status_fused "$s" "$f"; then
    record fused "s${s}f${f}" - FAILED
    fail "fused s$s f$f rc=$rc"
    return 1
  fi
  record fused "s${s}f${f}" - DONE
  log "DONE fused s$s f$f $(( $(date +%s) - t0 ))s"
  return 0
}

run_model() {
  local arm=$1 s=$2 f=$3 out=$RUN/students/${arm}_s${s}_f${f}
  if status_run "$s" "$f" "$arm"; then record "$arm" "s${s}f${f}" - SKIP_VALID; return 0; fi
  rm -rf "$out"
  local t0=$(date +%s) rc=0
  case $arm in
    hs)
      "$PY" "$REPO/src/baselines/train_hist.py" --budget 1000 --protocol v1 --arm hs --seed "$s" --fold "$f" --out-dir "$out" \
        > "$RUN/students/${arm}_s${s}_f${f}.log" 2>&1 || rc=$? ;;
    hdtm)
      "$PY" "$REPO/src/hdtm/train_hdt.py" --budget 1000 --protocol v1 --arm hdtm --seed "$s" --fold "$f" \
        --fused "$RUN/fused/B_s${s}_f${f}.npz" --out-dir "$out" \
        > "$RUN/students/${arm}_s${s}_f${f}.log" 2>&1 || rc=$? ;;
    pce)
      if ! status_pce "$s" "$f"; then
        "$PY" "$REPO/src/hdtm/pretrain_vad_repr.py" --budget 1000 --protocol v1 --mode pce --seed "$s" --fold "$f" \
          --out "$RUN/pretrain/pce_s${s}_f${f}.pth" > "$RUN/pretrain/pce_s${s}_f${f}.log" 2>&1 || rc=$?
      fi
      if [ $rc -eq 0 ] && status_pce "$s" "$f"; then
        "$PY" "$REPO/src/hdtm/train_hdt.py" --budget 1000 --protocol v1 --arm hdtm --seed "$s" --fold "$f" \
          --fused "$RUN/fused/B_s${s}_f${f}.npz" --encoder-init "$RUN/pretrain/pce_s${s}_f${f}.pth" \
          --out-dir "$out" > "$RUN/students/${arm}_s${s}_f${f}.log" 2>&1 || rc=$?
      fi ;;
    rankup3d)
      "$PY" "$REPO/scripts/vad_research/train_rankup3d_oof.py" --budget 1000 --protocol v1 --seed "$s" --fold "$f" \
        --out "$out" > "$RUN/students/${arm}_s${s}_f${f}.log" 2>&1 || rc=$? ;;
    *) record "$arm" "s${s}f${f}" - UNKNOWN; fail "unknown model $arm"; return 1 ;;
  esac
  if [ $rc -ne 0 ] || ! status_run "$s" "$f" "$arm"; then
    record "$arm" "s${s}f${f}" - FAILED
    fail "$arm s$s f$f rc=$rc"
    return 1
  fi
  record "$arm" "s${s}f${f}" - DONE
  log "DONE $arm s$s f$f $(( $(date +%s) - t0 ))s"
  return 0
}

FAILED=0
{
  log "=== LB1000 FORMAL QUEUE START models=$MODELS units=$UNIT_LIST pid=$$"
  log "=== PREFLIGHT protocol validation"
  "$PY" - <<'PY' >> "$LOG" 2>&1 || { log "PREFLIGHT FAILED"; exit 4; }
import sys
sys.path.insert(0, '/root/autodl-tmp/rankup_project/ssr_regression')
sys.path.insert(0, '/root/autodl-tmp/rankup_project/ssr_regression/src/hdtm')
from budget_protocol import BudgetProtocol
for s in range(3):
    for f in range(5):
        BudgetProtocol(1000, s, f).validate()
print('preflight OK: 15 units')
PY
  for unit in $UNIT_LIST; do
    set -- ${unit//:/ }
    s=$1; f=$2
    unit_ok=1
    for j in 0 1 2 3; do run_teacher "$s" "$f" "$j" || unit_ok=0; done
    if [ $unit_ok -eq 1 ]; then
      run_fusion "$s" "$f" || unit_ok=0
    else
      record fused "s${s}f${f}" - SKIP_INCOMPLETE_TEACHERS
      fail "fusion skipped s$s f$f: incomplete teacher set"
      unit_ok=0
    fi
    if [ $unit_ok -eq 0 ]; then
      for arm in $MODELS; do record "$arm" "s${s}f${f}" - SKIP_NO_FUSED; done
      log "UNIT s$s f$f INCOMPLETE: students skipped"
    fi
  done
  log "=== TEACHERS+FUSION PHASE DONE failed=$FAILED"
  for unit in $UNIT_LIST; do
    set -- ${unit//:/ }
    s=$1; f=$2
    if ! status_fused "$s" "$f"; then
      for arm in $MODELS; do record "$arm" "s${s}f${f}" - SKIP_NO_FUSED; done
      fail "students skipped s$s f$f: fused invalid"
      continue
    fi
    for arm in $MODELS; do run_model "$arm" "$s" "$f" || true; done
  done
  if [ $FAILED -eq 0 ]; then
    log "=== LB1000 FORMAL QUEUE DONE ok=true"
    echo "ok=true" > "$RUN/formal_queue.done"
  else
    log "=== LB1000 FORMAL QUEUE DONE ok=false failures=$FAILED"
    echo "ok=false failures=$FAILED" > "$RUN/formal_queue.done"
  fi
} >> "$LOG" 2>&1
exit $([ $FAILED -eq 0 ] && echo 0 || echo 1)
