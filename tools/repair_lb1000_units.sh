#!/bin/bash
# Repair the two 1000-label units whose teachers were killed by a co-scheduled OOM.
set -u
GLOBAL_ASSETS=${SSR_ASSETS:-/root/autodl-tmp/rankup_project}
mkdir -p "$GLOBAL_ASSETS/locks"
exec 8>"$GLOBAL_ASSETS/locks/gpu0.lock"
flock 8
REPO=/root/autodl-tmp/rankup_project/ssr_regression
PY=/root/autodl-tmp/rankup_project/envs/rankup/bin/python
A=/root/autodl-tmp/rankup_project
export SSR_ASSETS=$A
RUN=$A/m1_lb1000
LOG=$RUN/repair.log
check() { "$PY" "$REPO/tools/lb250_status.py" "$@" --budget 1000 --protocol v1 --quiet; }
FAILED=0
{
  echo "[$(date '+%F %T')] repair start"
  for unit in "2 2" "2 4"; do
    set -- $unit; s=$1; f=$2
    ok=1
    for j in 0 1 2 3; do
      if check teacher --seed "$s" --fold "$f" --j "$j"; then continue; fi
      "$PY" "$REPO/src/hdtm/train_teacher_hist.py" --budget 1000 --protocol v1 --seed "$s" --fold "$f" --j "$j" \
        --out "$RUN/teachers/B_s${s}_f${f}_j${j}.npz" > "$RUN/teachers/B_s${s}_f${f}_j${j}.log" 2>&1
      rc=$?
      check teacher --seed "$s" --fold "$f" --j "$j" || { echo "FAIL teacher s$s f$f j$j rc=$rc"; ok=0; FAILED=$((FAILED+1)); }
    done
    [ $ok -eq 1 ] || { echo "UNIT s$s f$f teachers incomplete"; continue; }
    if ! check fused --seed "$s" --fold "$f"; then
      "$PY" "$REPO/src/hdtm/make_fused_fold.py" --budget 1000 --protocol v1 --seed "$s" --fold "$f" > "$RUN/fused/B_s${s}_f${f}.log" 2>&1
      check fused --seed "$s" --fold "$f" || { echo "FAIL fused s$s f$f"; FAILED=$((FAILED+1)); continue; }
    fi
    for arm in hdtm hs pce; do
      if check run --seed "$s" --fold "$f" --arm "$arm"; then continue; fi
      if [ "$arm" = pce ] && ! check pce --seed "$s" --fold "$f"; then
        "$PY" "$REPO/src/hdtm/pretrain_vad_repr.py" --budget 1000 --protocol v1 --mode pce --seed "$s" --fold "$f" \
          --out "$RUN/pretrain/pce_s${s}_f${f}.pth" > "$RUN/pretrain/pce_s${s}_f${f}.log" 2>&1
      fi
      out=$RUN/students/${arm}_s${s}_f${f}
      rm -rf "$out"
      if [ "$arm" = hs ]; then
        "$PY" "$REPO/src/baselines/train_hist.py" --budget 1000 --protocol v1 --arm hs --seed "$s" --fold "$f" --out-dir "$out" \
          > "$RUN/students/${arm}_s${s}_f${f}.log" 2>&1
      elif [ "$arm" = hdtm ]; then
        "$PY" "$REPO/src/hdtm/train_hdt.py" --budget 1000 --protocol v1 --arm hdtm --seed "$s" --fold "$f" \
          --fused "$RUN/fused/B_s${s}_f${f}.npz" --out-dir "$out" > "$RUN/students/${arm}_s${s}_f${f}.log" 2>&1
      else
        "$PY" "$REPO/src/hdtm/train_hdt.py" --budget 1000 --protocol v1 --arm hdtm --seed "$s" --fold "$f" \
          --fused "$RUN/fused/B_s${s}_f${f}.npz" --encoder-init "$RUN/pretrain/pce_s${s}_f${f}.pth" \
          --out-dir "$out" > "$RUN/students/${arm}_s${s}_f${f}.log" 2>&1
      fi
      check run --seed "$s" --fold "$f" --arm "$arm" || { echo "FAIL $arm s$s f$f"; FAILED=$((FAILED+1)); }
    done
  done
  echo "[$(date '+%F %T')] repair done failed=$FAILED"
} >> "$LOG" 2>&1
exit $([ $FAILED -eq 0 ] && echo 0 || echo 1)
