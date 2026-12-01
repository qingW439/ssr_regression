#!/bin/bash
# Complete HDT-D (direct teacher-probability transfer) on the 15 formal 500-label units.
# Matched to HDT-M: same fused cache, student, init, data order, CE weight, steps, decoder.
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
RUN=$A/m1_hdt_runs
mkdir -p "$RUN" "$A/m1_hdt_gate/locks"
LOG=$RUN/hdtd_formal.log
FAILS=$RUN/hdtd_failures.txt
exec 9>"$A/m1_hdt_gate/locks/hdtd.lock"
if ! flock -n 9; then echo "another hdtd queue is running"; exit 3; fi
log() { echo "[$(date '+%F %T')] $*" >> "$LOG"; }
FAILED=0
status() { "$PY" "$REPO/tools/lb250_status.py" run --budget 500 --protocol v1 --seed "$1" --fold "$2" --arm hdtd --quiet; }

{
  log "=== HDTD 500 FORMAL QUEUE START pid=$$"
  for s in 0 1 2; do for f in 0 1 2 3 4; do
    if status "$s" "$f"; then log "SKIP hdtd s$s f$f (valid)"; continue; fi
    out=$RUN/hdtd_s${s}_f${f}
    rm -rf "$out"
    t0=$(date +%s)
    "$PY" "$REPO/src/hdtm/train_hdt.py" --budget 500 --protocol v1 --arm hdtd --seed "$s" --fold "$f" \
      --fused "$A/m1_hdt_gate/fused/B_s${s}_f${f}.npz" --out-dir "$out" \
      > "$RUN/hdtd_s${s}_f${f}.log" 2>&1
    rc=$?
    if [ $rc -ne 0 ] || ! status "$s" "$f"; then
      log "FAIL hdtd s$s f$f rc=$rc"
      echo "hdtd s$s f$f rc=$rc" >> "$FAILS"
      FAILED=$((FAILED + 1))
    else
      log "DONE hdtd s$s f$f $(( $(date +%s) - t0 ))s"
    fi
  done; done
  if [ $FAILED -eq 0 ]; then log "=== HDTD 500 QUEUE DONE ok=true"; echo ok=true > "$RUN/hdtd.done"
  else log "=== HDTD 500 QUEUE DONE ok=false failures=$FAILED"; echo "ok=false failures=$FAILED" > "$RUN/hdtd.done"; fi
} >> "$LOG" 2>&1
exit $([ $FAILED -eq 0 ] && echo 0 || echo 1)
