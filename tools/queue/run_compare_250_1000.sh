#!/usr/bin/env bash
# Resume matched comparisons one unit at a time with strict artifact acceptance.
set -u
set -o pipefail
PY=${PY:-/root/autodl-tmp/rankup_project/envs/rankup/bin/python}
REPO=${REPO:-/root/autodl-tmp/rankup_project/04_Shared/repositories/wq_m1}
ROOT=${ROOT:-/root/autodl-tmp/rankup_project/01_EmoBank}
OUT=${OUT:-$ROOT/matched/formal}
LOG=${LOG:-$ROOT/matched/logs_250_1000}
QUARANTINE=${QUARANTINE:-$ROOT/matched/quarantine}
VALIDATOR=${VALIDATOR:-$REPO/tools/queue/validate_unit.py}
MIN_FREE_G=${MIN_FREE_G:-8}
CHECK_GPU=${CHECK_GPU:-1}
BUDGETS=${BUDGETS:-'250 1000'}
MODELS=${MODELS:-'supervised_mlp mean_teacher rankup_rda_uvr rcus_uvr'}
SEEDS=${SEEDS:-'0 1 2'}
FOLDS=${FOLDS:-'0 1 2 3 4'}
RUN_HPL=${RUN_HPL:-1}
mkdir -p "$LOG" "$QUARANTINE" || exit 70
exec 9>"$ROOT/matched/compare_queue.lock"
flock -n 9 || { echo '[QUEUE_HALT] another compare queue holds the lock'; exit 75; }
trap 'echo "[QUEUE_HALT] interrupted"; exit 130' INT TERM
cd "$REPO" || exit 70
export PYTHONPATH=$REPO:$REPO/src:$REPO/src/hdtm:$REPO/src/matched:$REPO/src/external
if [ "$CHECK_GPU" = 1 ]; then
  "$PY" -c 'import torch; assert torch.cuda.is_available(), "GPU unavailable"' || exit 72
  gpu_pids=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | grep -E '^[0-9]+$' || true)
  if [ -n "$gpu_pids" ]; then echo "[QUEUE_HALT] GPU already occupied: $gpu_pids"; exit 75; fi
  uvr_sha=$(sha256sum "$ROOT/pretrained/roberta-base-uvr-clean/model.safetensors" | awk '{print $1}')
  if [ "$uvr_sha" != a4c4cca789ed8f960e610aa7b75c98cc7517fd335e1dac56945ecc7aae80306c ]; then echo "[QUEUE_HALT] frozen UVR weight hash mismatch"; exit 74; fi
fi
free_g() { df -Pk "$ROOT" | tail -1 | awk '{print int($4/1048576)}'; }
quarantine_dir() {
  local d=$1 reason=$2 q
  [ -d "$d" ] || return 0
  q="$QUARANTINE/$(basename "$d")_$(date +%Y%m%dT%H%M%S)_$$_$RANDOM"
  mv -- "$d" "$q" || return 1
  echo "[ISOLATE] $reason $d -> $q"
}
validate() {
  local model=$1 budget=$2 seed=$3 fold=$4 audit=$5
  "$PY" "$VALIDATOR" "$model" "$budget" "$seed" "$fold" > "$audit" 2>&1
}
run_unit() {
  local model=$1 script=$2 budget=$3 seed=$4 fold=$5 outdir logf auditf rc started
  if [ "$model" = hpl ]; then
    outdir="$ROOT/m1_clean_final/formal/lb${budget}/init-uvr_clean/target-gauss/students/hpl_s${seed}_f${fold}"
  else
    outdir="$OUT/lb${budget}/${model}/${model}_b${budget}_s${seed}_f${fold}"
  fi
  logf="$LOG/${model}_b${budget}_s${seed}_f${fold}.log"
  auditf="$LOG/${model}_b${budget}_s${seed}_f${fold}.audit.log"
  if [ -d "$outdir" ]; then
    if validate "$model" "$budget" "$seed" "$fold" "$auditf"; then
      echo "[SKIP_VALID] $model b$budget s$seed f$fold"
      return 0
    fi
    quarantine_dir "$outdir" invalid_existing || return 74
  fi
  if [ "$(free_g)" -lt "$MIN_FREE_G" ]; then
    echo "[QUEUE_HALT] disk free < ${MIN_FREE_G}G at $model b$budget s$seed f$fold"
    return 73
  fi
  started=$(date +%s)
  echo "[RUN] $model b$budget s$seed f$fold $(date '+%F %T') free=$(free_g)G"
  if [ "$model" = supervised_mlp ]; then
    "$PY" "$script" --arm off --budget "$budget" --seed "$seed" --fold "$fold" --save-base 0 --targets /dev/null --out-dir "$outdir" > "$logf" 2>&1
  elif [ "$model" = hpl ]; then
    "$PY" "$script" --budget "$budget" --seed "$seed" --fold "$fold" --out-dir "$outdir" > "$logf" 2>&1
  else
    "$PY" "$script" --budget "$budget" --seed "$seed" --fold "$fold" --save-base 0 > "$logf" 2>&1
  fi
  rc=$?
  if [ "$rc" -ne 0 ]; then
    echo "[FAIL] $model b$budget s$seed f$fold rc=$rc"
    quarantine_dir "$outdir" trainer_failed || return 74
    return "$rc"
  fi
  if ! validate "$model" "$budget" "$seed" "$fold" "$auditf"; then
    echo "[FAIL] $model b$budget s$seed f$fold postvalidation; see $auditf"
    quarantine_dir "$outdir" validation_failed || return 74
    return 71
  fi
  echo "[DONE_VALID] $model b$budget s$seed f$fold duration_s=$(($(date +%s)-started))"
}
run_checked() {
  local rc
  run_unit "$@" && return 0
  rc=$?
  echo "[QUEUE_HALT] $1 b$3 s$4 f$5 rc=$rc"
  exit "$rc"
}
echo "===== START $(date '+%F %T') free=$(free_g)G ====="
for b in $BUDGETS; do
  for m in $MODELS; do
    case "$m" in
      supervised_mlp) s=src/baselines/train_m1_clean.py ;;
      mean_teacher) s=src/matched/train_mean_teacher.py ;;
      rankup_rda_uvr) s=src/matched/train_rankuprda_uvr.py ;;
      rcus_uvr) s=src/matched/train_rcus_uvr.py ;;
      *) echo "unknown model $m"; exit 64 ;;
    esac
    for seed in $SEEDS; do for fold in $FOLDS; do
      run_checked "$m" "$s" "$b" "$seed" "$fold"
    done; done
  done
done
if [ "$RUN_HPL" = 1 ]; then
  for seed in $SEEDS; do for fold in $FOLDS; do
    run_checked hpl src/baselines/train_hpl.py 1000 "$seed" "$fold"
  done; done
fi
echo "===== END $(date '+%F %T') ====="
