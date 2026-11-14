#!/bin/bash
# JSR bounded pilot: seed0 / fold0 only.
#   ctrl : lambda_c = 0 (matched pure-supervision control)
#   jsr  : lambda_c frozen by Gate 0 (5% encoder-gradient budget)
#   shuf : negative control (positive pair = different sentence)
# Each arm: 1600-step fit -> base.pth -> 96-step pure-supervision readout (lambda_u=0).
# NOTE: the Supervisor holds /root/autodl-tmp/rankup_project/supervisor_gpu.lock;
#       per the Worker protocol we do NOT re-acquire it here.
set -u
R=${R:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}
PY=/root/autodl-tmp/rankup_project/envs/rankup/bin/python
DATA=/root/autodl-tmp/rankup_project/data/emobank_processed
PRE=/root/autodl-tmp/rankup_project/pretrained/roberta-base-simcse
MAIN=/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-avrrc
MAN=$MAIN/outputs/p0/fold_manifest.json
REF=/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-comp2/outputs/simcse_e0/seed0_fold0/base.pth
OUT=outputs/jsr/seed0_fold0
cd "$R" || exit 1
mkdir -p outputs/jsr/logs "$OUT"

G0=outputs/jsr/gate0/gate0.json
[ -s "$G0" ] || { echo "ABORT: missing $G0"; exit 2; }
DEC=$($PY -c "import json;print(json.load(open('$G0'))['decision'])")
[ "$DEC" = "PASS" ] || { echo "ABORT: Gate 0 decision=$DEC"; exit 3; }
LAM=$($PY -c "import json;print(json.load(open('$G0'))['gradient']['lambda_c_5pct_budget'])")
echo "Gate0 PASS lambda_c=$LAM"

T0=$(date +%s)
RC=0
for ARM in ctrl jsr shuf; do
  if [ "$ARM" = "ctrl" ]; then CW=0; else CW=$LAM; fi
  echo "=== FIT $ARM lambda_c=$CW $(date +%H:%M:%S) ==="
  $PY -u scripts/vad_research/train_jsr_fit.py --arm "$ARM" --fold 0 --data-seed 0 \
    --out-dir "$OUT/$ARM" --steps 1600 --batch-size 64 --lr 1e-4 \
    --contrast-weight "$CW" --save-ckpt --device cuda \
    2>&1 | tee "outputs/jsr/logs/${ARM}_fit.log"
  rc=${PIPESTATUS[0]}
  [ "$rc" = 0 ] || { echo "FIT $ARM FAILED rc=$rc"; exit 11; }
done

for ARM in ctrl jsr shuf; do
  echo "=== READOUT $ARM $(date +%H:%M:%S) ==="
  $PY -u scripts/vad_research/train_oof_fold.py --fold 0 --manifest "$MAN" \
    --data-seed 0 --data-root "$DATA" --pretrain-path "$PRE" \
    --out-dir "$OUT/$ARM/sup96" --device cuda --init-ckpt "$OUT/$ARM/base.pth" \
    --jacf-steps 96 --lambda-u 0.0 --pseudo-mode teacher \
    --diff-weight 0.0 --fgrc-weight 0.0 --cons-weight 0.0 \
    2>&1 | tee "outputs/jsr/logs/${ARM}_readout.log"
  rc=${PIPESTATUS[0]}
  [ "$rc" = 0 ] || { echo "READOUT $ARM FAILED rc=$rc"; exit 12; }
done

$PY scripts/vad_research/check_ctrl_repro.py --new "$OUT/ctrl/base.pth" --ref "$REF" \
  --out "$OUT/ctrl_reproduction.json" 2>&1 | tee outputs/jsr/logs/ctrl_repro.log
rc=${PIPESTATUS[0]}
[ "$rc" = 0 ] || { echo "CTRL REPRO CHECK FAILED rc=$rc"; exit 13; }

$PY scripts/vad_research/jsr_summarize.py --arm-root "$OUT" --gate0 "$G0" \
  --out outputs/jsr/jsr_summary.json 2>&1 | tee outputs/jsr/logs/jsr_summarize.log
rc=${PIPESTATUS[0]}
[ "$rc" = 0 ] || { echo "SUMMARIZE FAILED rc=$rc"; exit 14; }

T1=$(date +%s)
$PY scripts/vad_research/append_history_jsr.py --phase pilot --gate0 "$G0" \
  --summary outputs/jsr/jsr_summary.json --gpu-seconds "$((T1-T0))" --exit-code 0 \
  --worktree "$R" --record-out outputs/jsr/pilot/history_record.json \
  --command "$PY scripts/vad_research/train_jsr_fit.py --arm {ctrl,jsr,shuf} ...; $PY scripts/vad_research/train_oof_fold.py ... --jacf-steps 96 --lambda-u 0; $PY scripts/vad_research/jsr_summarize.py" \
  2>&1 | tee outputs/jsr/logs/jsr_history.log
rc=${PIPESTATUS[0]}
echo "PILOT done rc=$rc seconds=$((T1-T0))"
exit $rc
