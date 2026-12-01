#!/bin/bash
# Run one student arm across the 15 formal LB1000 units (secondary lane).
# Usage: ARM=rankup3d bash tools/run_lb250_arm.sh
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
ARM=${ARM:?ARM required}
RUN=$A/m1_lb1000
mkdir -p "$RUN/students" "$RUN/locks"
LOG=$RUN/lane_${ARM}.log
FAILS=$RUN/lane_${ARM}_failures.txt
exec 9>"$RUN/locks/lane_${ARM}.lock"
if ! flock -n 9; then echo "lane $ARM already running"; exit 3; fi
log() { echo "[$(date '+%F %T')] $*" >> "$LOG"; }
status_run() { "$PY" "$REPO/tools/lb250_status.py" run --budget 1000 --protocol v1 --seed "$1" --fold "$2" --arm "$ARM" --quiet; }
status_fused() { "$PY" "$REPO/tools/lb250_status.py" fused --budget 1000 --protocol v1 --seed "$1" --fold "$2" --quiet; }
FAILED=0
{
  log "=== LANE $ARM START pid=$$"
  for s in 0 1 2; do for f in 0 1 2 3 4; do
    if ! status_fused "$s" "$f"; then log "SKIP s$s f$f: fused invalid"; continue; fi
    if status_run "$s" "$f"; then log "SKIP s$s f$f: valid"; continue; fi
    out=$RUN/students/${ARM}_s${s}_f${f}
    rm -rf "$out"
    t0=$(date +%s) rc=0
    case $ARM in
      hs) "$PY" "$REPO/src/baselines/train_hist.py" --budget 1000 --protocol v1 --arm hs --seed "$s" --fold "$f" --out-dir "$out" \
            > "$RUN/students/${ARM}_s${s}_f${f}.log" 2>&1 || rc=$? ;;
      hdtm) "$PY" "$REPO/src/hdtm/train_hdt.py" --budget 1000 --protocol v1 --arm hdtm --seed "$s" --fold "$f" \
            --fused "$RUN/fused/B_s${s}_f${f}.npz" --out-dir "$out" > "$RUN/students/${ARM}_s${s}_f${f}.log" 2>&1 || rc=$? ;;
      pce)
        ck=$RUN/pretrain/pce_s${s}_f${f}.pth
        if ! "$PY" "$REPO/tools/lb250_status.py" pce --budget 1000 --protocol v1 --seed "$s" --fold "$f" --quiet; then
          "$PY" "$REPO/src/hdtm/pretrain_vad_repr.py" --budget 1000 --protocol v1 --mode pce --seed "$s" --fold "$f" \
            --out "$ck" > "$RUN/pretrain/pce_s${s}_f${f}.log" 2>&1 || rc=$?
        fi
        if [ $rc -eq 0 ]; then
          "$PY" "$REPO/src/hdtm/train_hdt.py" --budget 1000 --protocol v1 --arm hdtm --seed "$s" --fold "$f" \
            --fused "$RUN/fused/B_s${s}_f${f}.npz" --encoder-init "$ck" --out-dir "$out" \
            > "$RUN/students/${ARM}_s${s}_f${f}.log" 2>&1 || rc=$?
        fi ;;
      rankup3d) "$PY" "$REPO/scripts/vad_research/train_rankup3d_oof.py" --budget 1000 --protocol v1 --seed "$s" --fold "$f" --out "$out" \
            > "$RUN/students/${ARM}_s${s}_f${f}.log" 2>&1 || rc=$? ;;
      *) log "unknown arm $ARM"; exit 2 ;;
    esac
    if [ $rc -ne 0 ] || ! status_run "$s" "$f"; then
      log "FAIL $ARM s$s f$f rc=$rc"; echo "$ARM s$s f$f rc=$rc" >> "$FAILS"; FAILED=$((FAILED+1))
    else
      log "DONE $ARM s$s f$f $(( $(date +%s) - t0 ))s"
    fi
  done; done
  log "=== LANE $ARM DONE failed=$FAILED"
} >> "$LOG" 2>&1
exit $([ $FAILED -eq 0 ] && echo 0 || echo 1)
