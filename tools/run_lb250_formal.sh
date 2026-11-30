#!/bin/bash
# LB250 formal 15-fold queue (prepared; run only after the dev3 model decision).
# Usage: MODELS="pce" UNITS="all" bash tools/run_lb250_formal.sh
set -u
REPO=/root/autodl-tmp/rankup_project/ssr_regression
PY=/root/autodl-tmp/rankup_project/envs/rankup/bin/python
A=/root/autodl-tmp/rankup_project
export SSR_ASSETS=$A
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
RUN=$A/m1_lb250
mkdir -p "$RUN/teachers" "$RUN/fused" "$RUN/pretrain" "$RUN/students"
LOG=$RUN/formal_queue.log
MODELS=${MODELS:-pce}
UNITS=${UNITS:-all}
log() { echo "[$(date '+%F %T')] $*" >> "$LOG"; }

if [ "$UNITS" = all ]; then
  UNIT_LIST=""
  for s in 0 1 2; do for f in 0 1 2 3 4; do UNIT_LIST="$UNIT_LIST $s:$f"; done; done
else
  UNIT_LIST=$UNITS
fi

run_teacher() {
  local s=$1 f=$2 j=$3 out=$RUN/teachers/B_s${s}_f${f}_j${j}.npz
  if [ -f "$out" ] && "$PY" "$REPO/tools/check_teacher_cache.py" "$s" "$f" --teacher "$j" --budget 250 >/dev/null 2>&1; then return 0; fi
  "$PY" "$REPO/src/hdtm/train_teacher_hist.py" --budget 250 --seed "$s" --fold "$f" --j "$j" --out "$out" \
    > "$RUN/teachers/B_s${s}_f${f}_j${j}.log" 2>&1 || { log "FAIL teacher s$s f$f j$j"; return 1; }
  log "DONE teacher s$s f$f j$j"
}

run_fusion() {
  local s=$1 f=$2 out=$RUN/fused/B_s${s}_f${f}.npz
  if [ -f "$out" ]; then return 0; fi
  "$PY" "$REPO/src/hdtm/make_fused_fold.py" --budget 250 --seed "$s" --fold "$f" > "$RUN/fused/B_s${s}_f${f}.log" 2>&1 \
    || { log "FAIL fused s$s f$f"; return 1; }
  log "DONE fused s$s f$f"
}

run_model() {
  local arm=$1 s=$2 f=$3 out=$RUN/students/${arm}_s${s}_f${f}
  [ -f "$out/result.json" ] && return 0
  case $arm in
    hs) "$PY" "$REPO/src/baselines/train_hist.py" --budget 250 --arm hs --seed "$s" --fold "$f" --out-dir "$out" \
          > "$RUN/students/${arm}_s${s}_f${f}.log" 2>&1 ;;
    hdtm) "$PY" "$REPO/src/hdtm/train_hdt.py" --budget 250 --arm hdtm --seed "$s" --fold "$f" \
          --fused "$RUN/fused/B_s${s}_f${f}.npz" --out-dir "$out" > "$RUN/students/${arm}_s${s}_f${f}.log" 2>&1 ;;
    pce)
      local ck=$RUN/pretrain/pce_s${s}_f${f}.pth
      [ -f "$ck" ] || "$PY" "$REPO/src/hdtm/pretrain_vad_repr.py" --budget 250 --mode pce --seed "$s" --fold "$f" \
        --out "$ck" > "$RUN/pretrain/pce_s${s}_f${f}.log" 2>&1 || { log "FAIL pretrain s$s f$f"; return 1; }
      "$PY" "$REPO/src/hdtm/train_hdt.py" --budget 250 --arm hdtm --seed "$s" --fold "$f" \
        --fused "$RUN/fused/B_s${s}_f${f}.npz" --encoder-init "$ck" --out-dir "$out" \
        > "$RUN/students/${arm}_s${s}_f${f}.log" 2>&1 ;;
    rankup3d) "$PY" "$REPO/scripts/vad_research/train_rankup3d_oof.py" --budget 250 --seed "$s" --fold "$f" --out "$out" \
          > "$RUN/students/${arm}_s${s}_f${f}.log" 2>&1 ;;
    *) log "UNKNOWN model $arm"; return 1 ;;
  esac
  [ -f "$out/result.json" ] && log "DONE $arm s$s f$f" || log "FAIL $arm s$s f$f"
}

{
  log "=== LB250 FORMAL QUEUE START models=$MODELS units=$UNIT_LIST pid=$$"
  for unit in $UNIT_LIST; do
    set -- ${unit//:/ }
    s=$1; f=$2
    for j in 0 1 2 3; do run_teacher "$s" "$f" "$j"; done
    run_fusion "$s" "$f"
  done
  log "=== FORMAL TEACHERS+FUSION DONE"
  for unit in $UNIT_LIST; do
    set -- ${unit//:/ }
    for arm in $MODELS; do run_model "$arm" "$1" "$2"; done
  done
  log "=== LB250 FORMAL QUEUE DONE"
} >> "$LOG" 2>&1
