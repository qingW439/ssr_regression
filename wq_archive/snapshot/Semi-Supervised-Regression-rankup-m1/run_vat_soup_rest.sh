#!/bin/bash
set -u
cd /root/autodl-tmp/rankup_project/Semi-Supervised-Regression-rankup-m1
export OMP_NUM_THREADS=8
PY=/root/autodl-tmp/rankup_project/envs/rankup/bin/python
for F in 1 2 3 4; do
  V=outputs/rankup_m1/vat_seed0_fold${F}
  [ -s "$V/sup96/oof_predictions.parquet" ] || {
    rm -rf $V
    $PY -u scripts/vad_research/train_rankup_vat.py --fold $F --data-seed 0 \
      --manifest /root/autodl-tmp/rankup_project/Semi-Supervised-Regression-avrrc/outputs/p0/fold_manifest.json \
      --out-dir $V --steps 1600 --batch-size 64 --lr 1e-4 --device cuda >> outputs/rankup_m1/vat_rest.log 2>&1
    $PY -u /root/autodl-tmp/rankup_project/Semi-Supervised-Regression-comp2/scripts/vad_research/train_oof_fold.py \
      --fold $F --data-seed 0 --manifest /root/autodl-tmp/rankup_project/Semi-Supervised-Regression-avrrc/outputs/p0/fold_manifest.json \
      --data-root /root/autodl-tmp/rankup_project/data/emobank_processed --pretrain-path /root/autodl-tmp/rankup_project/pretrained/roberta-base-simcse \
      --out-dir $V/sup96 --device cuda --init-ckpt $V/base.pth --jacf-steps 96 --lambda-u 0.0 --diff-weight 0.0 >> outputs/rankup_m1/vat_rest.log 2>&1
  }
  S=outputs/rankup_m1/soup_seed0_fold${F}
  [ -s "$S/sup96/oof_predictions.parquet" ] || {
    rm -rf $S; mkdir -p $S
    B2=/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-comp2/outputs/simcse_e0/seed0_fold${F}/base.pth
    $PY - <<PY
import torch
b=torch.load("$B2",map_location="cpu",weights_only=False)["model"]
v=torch.load("$V/base.pth",map_location="cpu",weights_only=False)["model"]
assert set(b)==set(v)
s={k:(0.5*b[k].float()+0.5*v[k].float()).to(b[k].dtype) if b[k].is_floating_point() else b[k].clone() for k in b}
torch.save({"model":s,"steps":1600,"lr":1e-4,"batch_size":64,"fold":$F,"soup":"b2+vat"}, "$S/base.pth")
PY
    $PY -u /root/autodl-tmp/rankup_project/Semi-Supervised-Regression-comp2/scripts/vad_research/train_oof_fold.py \
      --fold $F --data-seed 0 --manifest /root/autodl-tmp/rankup_project/Semi-Supervised-Regression-avrrc/outputs/p0/fold_manifest.json \
      --data-root /root/autodl-tmp/rankup_project/data/emobank_processed --pretrain-path /root/autodl-tmp/rankup_project/pretrained/roberta-base-simcse \
      --out-dir $S/sup96 --device cuda --init-ckpt $S/base.pth --jacf-steps 96 --lambda-u 0.0 --diff-weight 0.0 >> outputs/rankup_m1/soup_rest.log 2>&1
  }
  echo "fold$F done $(date +%H:%M)" >> outputs/rankup_m1/soup_rest.log
done
echo ALL_DONE >> outputs/rankup_m1/soup_done.log
