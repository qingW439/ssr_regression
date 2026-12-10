#!/bin/bash
# Unified-encoder matched queue: 4 models x 15 units (3 seeds x 5 folds), 500 budget.
# Order: Supervised-MLP -> Mean Teacher -> RankUp+RDA-UVR -> SSR-RCUS-UVR.
set -u
PY=/root/autodl-tmp/rankup_project/envs/rankup/bin/python
REPO=/root/autodl-tmp/rankup_project/ssr_clean
ROOT=/root/autodl-tmp/rankup_project
OUT=$ROOT/matched/formal/lb500
LOG=$ROOT/matched/logs
mkdir -p "$LOG"
cd "$REPO"
export PYTHONPATH=$REPO:$REPO/src:$REPO/src/hdtm:$REPO/src/matched:$REPO/src/external

FAIL=0
run_unit() {
  local model=$1; shift
  local script=$1; shift
  local seed=$1; shift
  local fold=$1; shift
  local extra="$*"
  local outdir=$OUT/$model/${model}_b500_s${seed}_f${fold}
  local logf=$LOG/${model}_b500_s${seed}_f${fold}.log
  if [ -f "$outdir/result.json" ]; then
    echo "[SKIP] $model s${seed} f${fold} (result.json exists)"
    return 0
  fi
  if [ -d "$outdir" ]; then rm -rf "$outdir"; fi
  echo "[RUN ] $model s${seed} f${fold} $(date '+%F %T')"
  $PY "$script" --seed "$seed" --fold "$fold" $extra > "$logf" 2>&1
  local rc=$?
  if [ $rc -ne 0 ]; then
    echo "[FAIL] $model s${seed} f${fold} rc=$rc log=$logf $(date '+%F %T')"
    FAIL=$((FAIL+1))
    return 0
  fi
  echo "[DONE] $model s${seed} f${fold} $(date '+%F %T')"
}

echo "===== START $(date '+%F %T') ====="
for model in supervised_mlp mean_teacher rankup_rda_uvr rcus_uvr; do
  case $model in
    supervised_mlp) script=src/baselines/train_m1_clean.py ;;
    mean_teacher) script=src/matched/train_mean_teacher.py ;;
    rankup_rda_uvr) script=src/matched/train_rankuprda_uvr.py ;;
    rcus_uvr) script=src/matched/train_rcus_uvr.py ;;
  esac
  echo "----- MODEL $model -----"
  for s in 0 1 2; do
    for f in 0 1 2 3 4; do
      if [ "$model" = "supervised_mlp" ]; then
        run_unit "$model" "$script" "$s" "$f" "--arm off --budget 500 --targets /dev/null --out-dir $OUT/$model/${model}_b500_s${s}_f${f}"
      else
        run_unit "$model" "$script" "$s" "$f"
      fi
    done
  done
  n=$(find "$OUT/$model" -maxdepth 2 -name result.json 2>/dev/null | wc -l)
  echo "[MODEL CHECK] $model : $n/15 result.json"
  if [ "$n" -ne 15 ]; then echo "[WARN] $model incomplete ($n/15)"; fi
done
echo "===== END $(date '+%F %T') failures=$FAIL ====="
