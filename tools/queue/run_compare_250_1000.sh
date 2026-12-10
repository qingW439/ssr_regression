#!/bin/bash
# 250/1000 unified-encoder + HPL-UVR queue (ready for GPU; NOT executed while GPU absent).
# Uses research/wq-compare (src/matched with --budget). Reuses 500-label 60 units (skips existing).
set -u
PY=${PY:-/root/autodl-tmp/rankup_project/envs/rankup/bin/python}
REPO=/root/autodl-tmp/rankup_project/ssr_compare
ROOT=/root/autodl-tmp/rankup_project
LOG=$ROOT/matched/logs_250_1000
mkdir -p "$LOG"
cd "$REPO"
export PYTHONPATH=$REPO:$REPO/src:$REPO/src/hdtm:$REPO/src/matched:$REPO/src/external

run_unit() {
  local model=$1 script=$2 budget=$3 seed=$4 fold=$5 extra=${6:-}
  local outdir
  if [ "$model" = "hpl" ]; then
    outdir=$ROOT/m1_clean_final/formal/lb${budget}/init-uvr_clean/target-gauss/students/hpl_s${seed}_f${fold}
  else
    outdir=$ROOT/matched/formal/lb${budget}/${model}/${model}_b${budget}_s${seed}_f${fold}
  fi
  local logf=$LOG/${model}_b${budget}_s${seed}_f${fold}.log
  if [ -f "$outdir/result.json" ]; then echo "[SKIP] $model b$budget s$seed f$fold"; return 0; fi
  if [ -d "$outdir" ]; then rm -rf "$outdir"; fi
  echo "[RUN ] $model b$budget s$seed f$fold $(date '+%F %T')"
  if [ "$model" = "supervised_mlp" ]; then
    $PY "$script" --arm off --budget "$budget" --seed "$seed" --fold "$fold" --targets /dev/null --out-dir "$outdir" > "$logf" 2>&1
  elif [ "$model" = "hpl" ]; then
    $PY "$script" --budget "$budget" --seed "$seed" --fold "$fold" --out-dir "$outdir" > "$logf" 2>&1
  else
    $PY "$script" --budget "$budget" --seed "$seed" --fold "$fold" > "$logf" 2>&1
  fi
  local rc=$?
  if [ $rc -ne 0 ]; then echo "[FAIL] $model b$budget s$seed f$fold rc=$rc"; else echo "[DONE] $model b$budget s$seed f$fold"; fi
}

echo "===== START $(date '+%F %T') ====="
for b in 250 1000; do
  for m in supervised_mlp mean_teacher rankup_rda_uvr rcus_uvr; do
    case $m in
      supervised_mlp) s=src/baselines/train_m1_clean.py ;;
      mean_teacher) s=src/matched/train_mean_teacher.py ;;
      rankup_rda_uvr) s=src/matched/train_rankuprda_uvr.py ;;
      rcus_uvr) s=src/matched/train_rcus_uvr.py ;;
    esac
    for seed in 0 1 2; do for fold in 0 1 2 3 4; do run_unit "$m" "$s" "$b" "$seed" "$fold"; done; done
  done
done
# HPL-UVR 1000 (internal train_hpl.py)
for seed in 0 1 2; do for fold in 0 1 2 3 4; do run_unit hpl src/baselines/train_hpl.py 1000 "$seed" "$fold"; done; done
echo "===== END $(date '+%F %T') ====="
