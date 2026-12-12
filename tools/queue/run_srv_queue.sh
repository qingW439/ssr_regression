#!/bin/bash
set -u
PY=/root/autodl-tmp/rankup_project/envs/rankup/bin/python
REPO=/root/autodl-tmp/rankup_project/04_Shared/repositories/wq_m1
ROOT=/root/autodl-tmp/rankup_project/01_EmoBank
LOG=$ROOT/matched/logs_srv
mkdir -p "$LOG"
cd "$REPO" || exit 70
export PYTHONPATH=$REPO:$REPO/src:$REPO/src/hdtm:$REPO/src/matched
free_g() { df -Pk /root/autodl-tmp | tail -1 | awk '{print int($4/1048576)}'; }
for b in 250 500 1000; do
  for s in 0 1 2; do
    for f in 0 1 2 3 4; do
      out=$ROOT/matched/formal/lb$b/srv_slstm/srv_slstm_b${b}_s${s}_f${f}
      if [ -f "$out/result.json" ]; then echo "[SKIP] srv b$b s$s f$f"; continue; fi
      if [ "$(free_g)" -lt 2 ]; then echo "[STOP] disk < 2G at srv b$b s$s f$f"; exit 0; fi
      echo "[RUN] srv b$b s$s f$f $(date '+%F %T') free=$(free_g)G"
      $PY src/matched/train_srv_slstm.py --budget "$b" --seed "$s" --fold "$f" > "$LOG/srv_b${b}_s${s}_f${f}.log" 2>&1
      rc=$?
      echo "[DONE] srv b$b s$s f$f rc=$rc"
    done
  done
done
