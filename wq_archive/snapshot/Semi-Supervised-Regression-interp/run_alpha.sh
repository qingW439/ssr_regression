#!/bin/bash
set -u
cd /root/autodl-tmp/rankup_project/Semi-Supervised-Regression-interp
export OMP_NUM_THREADS=8
PY=/root/autodl-tmp/rankup_project/envs/rankup/bin/python
ALPHA=$1; TAG=$2; shift 2
MP=outputs/interp/models/${TAG}
if [ ! -d "$MP" ]; then
  $PY -u scripts/vad_research/make_interp_model.py --alpha $ALPHA --out $MP >> outputs/interp/models_build.log 2>&1
fi
for F in "$@"; do
  OUT=outputs/interp/${TAG}_seed0_fold${F}
  if [ -s "$OUT/sup96/oof_predictions.parquet" ]; then continue; fi
  $PY -u /root/autodl-tmp/rankup_project/Semi-Supervised-Regression-comp2/scripts/vad_research/audit_sup_recipe_fold.py \
    --fold $F --data-seed 0 --manifest /root/autodl-tmp/rankup_project/Semi-Supervised-Regression-avrrc/outputs/p0/fold_manifest.json \
    --data-root /root/autodl-tmp/rankup_project/data/emobank_processed --pretrain-path $MP \
    --out-dir $OUT --steps 1600 --lr 1e-4 --batch-size 64 --device cuda --save-ckpt >> outputs/interp/${TAG}.log 2>&1
  $PY -u /root/autodl-tmp/rankup_project/Semi-Supervised-Regression-comp2/scripts/vad_research/train_oof_fold.py \
    --fold $F --data-seed 0 --manifest /root/autodl-tmp/rankup_project/Semi-Supervised-Regression-avrrc/outputs/p0/fold_manifest.json \
    --data-root /root/autodl-tmp/rankup_project/data/emobank_processed --pretrain-path $MP \
    --out-dir $OUT/sup96 --device cuda --init-ckpt $OUT/base.pth \
    --jacf-steps 96 --lambda-u 0.0 --diff-weight 0.0 >> outputs/interp/${TAG}.log 2>&1
  sha256sum $OUT/base.pth >> outputs/interp/${TAG}_base_sha256.txt
  rm -f $OUT/base.pth
  echo "FOLD $F DONE $(date +%H:%M)" >> outputs/interp/${TAG}.log
done
echo ALL_DONE >> outputs/interp/${TAG}.log
