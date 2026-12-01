#!/bin/bash
# Frozen v2 development queue. Resume only after validating every dependency.
set -euo pipefail
REPO=/root/autodl-tmp/rankup_project/ssr_regression
PY=/root/autodl-tmp/rankup_project/envs/rankup/bin/python
A=/root/autodl-tmp/rankup_project
export SSR_ASSETS=$A PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MALLOC_ARENA_MAX=1
if [ ! -e /dev/nvidia0 ] || ! "$PY" -c 'import torch; assert torch.cuda.is_available()'; then
  echo 'BLOCKED: GPU device and torch.cuda are required' >&2; exit 2
fi
mkdir -p "$A/locks" "$A/m1_v2_final"
exec 8>"$A/locks/gpu0.lock"; flock 8
LOG=$A/m1_v2_final/v2_500_matched.log
status() { "$PY" "$REPO/tools/lb250_status.py" "$1" --protocol v2 --budget 500 --seed "$s" --fold "$f" --init "$init" "${@:2}" --quiet; }
log() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }
quarantine() {
  local path=$1
  if [ -e "$path" ]; then
    local dest="${path}.incomplete.$(date +%s).$$"
    mv -- "$path" "$dest"
    log "isolated $path -> $dest"
  fi
}
run() {
  local label=$1; shift
  local start=$SECONDS
  log "START $label"
  if "$@" >> "$LOG" 2>&1; then
    log "END $label elapsed_sec=$((SECONDS-start))"
  else
    log "FAIL $label elapsed_sec=$((SECONDS-start))"
    return 1
  fi
}
for unit in '0 1' '1 2' '2 3'; do
  read -r s f <<< "$unit"
  for init in raw uvr_v2; do
    "$PY" -c "import sys; sys.path.insert(0, '$REPO/src/hdtm'); from initialization import resolve_init; resolve_init('$init','v2')"
    B=$A/m1_v2_final/lb500/init-${init}/target-gauss
    for j in 0 1 2 3; do
      out=$B/teachers/B_s${s}_f${f}_j${j}.npz
      if status teacher --j "$j"; then log "REUSE teacher $init s$s f$f j$j"; continue; fi
      quarantine "$out"
      run "teacher $init s$s f$f j$j" "$PY" "$REPO/src/hdtm/train_teacher_hist.py" \
        --protocol v2 --budget 500 --seed "$s" --fold "$f" --j "$j" --init "$init" --target gauss --out "$out"
      status teacher --j "$j" || { quarantine "$out"; exit 1; }
    done
    fused=$B/fused/B_s${s}_f${f}.npz
    if ! status fused; then
      quarantine "$fused"
      run "fused $init s$s f$f" "$PY" "$REPO/src/hdtm/make_fused_fold.py" \
        --protocol v2 --budget 500 --seed "$s" --fold "$f" --init "$init" --target gauss
      status fused || { quarantine "$fused"; exit 1; }
    else log "REUSE fused $init s$s f$f"; fi
    for arm in hs hdtm hdtd; do
      out=$B/students/${arm}_s${s}_f${f}
      if status run --arm "$arm"; then log "REUSE $arm $init s$s f$f"; continue; fi
      quarantine "$out"
      if [ "$arm" = hs ]; then
        run "hs $init s$s f$f" "$PY" "$REPO/src/baselines/train_hist.py" --protocol v2 --budget 500 \
          --seed "$s" --fold "$f" --arm hs --init "$init" --out-dir "$out"
      else
        run "$arm $init s$s f$f" "$PY" "$REPO/src/hdtm/train_hdt.py" --protocol v2 --budget 500 \
          --seed "$s" --fold "$f" --arm "$arm" --init "$init" --fused "$fused" --out-dir "$out"
      fi
      status run --arm "$arm" || { quarantine "$out"; exit 1; }
    done
    # P-CE for both raw and uvr_v2; only initialization changes.
    ck=$B/pretrain/pce_s${s}_f${f}.pth
    if ! status pce; then
      quarantine "$ck"
      run "pce pretrain $init s$s f$f" "$PY" "$REPO/src/hdtm/pretrain_vad_repr.py" --protocol v2 \
        --budget 500 --seed "$s" --fold "$f" --mode pce --init "$init" --out "$ck"
      status pce || { quarantine "$ck"; exit 1; }
    else log "REUSE pce pretrain $init s$s f$f"; fi
    out=$B/students/pce_s${s}_f${f}
    if status run --arm pce; then log "REUSE pce student $init s$s f$f"; continue; fi
    quarantine "$out"
    run "pce student $init s$s f$f" "$PY" "$REPO/src/hdtm/train_hdt.py" --protocol v2 --budget 500 \
      --seed "$s" --fold "$f" --arm hdtm --init "$init" --fused "$fused" \
      --encoder-init "$ck" --out-dir "$out"
    status run --arm pce || { quarantine "$out"; exit 1; }
  done
done
log 'v2 500 matched DONE'
