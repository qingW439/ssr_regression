#!/bin/bash
# 500-label matched development: H-S/HDT-M with raw vs uvr_v2, plus P-CE (uvr_v2).
set -u
REPO=/root/autodl-tmp/rankup_project/ssr_regression
PY=/root/autodl-tmp/rankup_project/envs/rankup/bin/python
A=/root/autodl-tmp/rankup_project
export SSR_ASSETS=$A
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p "$A/locks"
exec 8>"$A/locks/gpu0.lock"; flock 8
LOG=$A/m1_v2_final/v2_500_matched.log
mkdir -p "$(dirname "$LOG")"
status() { "$PY" "$REPO/tools/lb250_status.py" run --protocol v2 --budget 500 --seed "$1" --fold "$2" --arm "$3" --init "$4" --quiet; }
log() { echo "[$(date '+%F %T')] $*" >> "$LOG"; }
for unit in "0 1" "1 2" "2 3"; do
  set -- $unit; s=$1; f=$2
  for init in raw uvr_v2; do
    for j in 0 1 2 3; do
      out=$A/m1_v2_final/lb500/init-${init}/target-gauss/teachers/B_s${s}_f${f}_j${j}.npz
      [ -f "$out" ] && continue
      log "teacher init=$init s$s f$f j$j"
      "$PY" "$REPO/src/hdtm/train_teacher_hist.py" --protocol v2 --budget 500 --seed "$s" --fold "$f" --j "$j" \
        --init "$init" --target gauss --out "$out" >> "$LOG" 2>&1 || log "FAIL teacher $init s$s f$f j$j"
    done
    "$PY" "$REPO/src/hdtm/make_fused_fold.py" --protocol v2 --budget 500 --seed "$s" --fold "$f" \
      --init "$init" --target gauss >> "$LOG" 2>&1 || log "FAIL fused $init s$s f$f"
    for arm in hs hdtm; do
      status "$s" "$f" "$arm" "$init" && continue
      log "$arm init=$init s$s f$f"
      out=$A/m1_v2_final/lb500/init-${init}/target-gauss/students/${arm}_s${s}_f${f}
      if [ "$arm" = hs ]; then
        "$PY" "$REPO/src/baselines/train_hist.py" --protocol v2 --budget 500 --seed "$s" --fold "$f" --arm hs \
          --init "$init" --out-dir "$out" >> "$LOG" 2>&1 || log "FAIL hs $init s$s f$f"
      else
        "$PY" "$REPO/src/hdtm/train_hdt.py" --protocol v2 --budget 500 --seed "$s" --fold "$f" --arm hdtm \
          --init "$init" --fused "$A/m1_v2_final/lb500/init-${init}/target-gauss/fused/B_s${s}_f${f}.npz" \
          --out-dir "$out" >> "$LOG" 2>&1 || log "FAIL hdtm $init s$s f$f"
      fi
    done
  done
  # P-CE with uvr_v2 initialization
  status "$s" "$f" pce uvr_v2 && continue
  log "P-CE s$s f$f"
  ck=$A/m1_v2_final/lb500/init-uvr_v2/target-gauss/pretrain/pce_s${s}_f${f}.pth
  "$PY" "$REPO/src/hdtm/pretrain_vad_repr.py" --protocol v2 --budget 500 --seed "$s" --fold "$f" --mode pce \
    --init uvr_v2 --out "$ck" >> "$LOG" 2>&1 || log "FAIL pce pretrain s$s f$f"
  "$PY" "$REPO/src/hdtm/train_hdt.py" --protocol v2 --budget 500 --seed "$s" --fold "$f" --arm hdtm \
    --init uvr_v2 --fused "$A/m1_v2_final/lb500/init-uvr_v2/target-gauss/fused/B_s${s}_f${f}.npz" \
    --encoder-init "$ck" --out-dir "$A/m1_v2_final/lb500/init-uvr_v2/target-gauss/students/pce_s${s}_f${f}" \
    >> "$LOG" 2>&1 || log "FAIL pce student s$s f$f"
done
log "=== v2 500 matched DONE"
echo "done: $LOG"
