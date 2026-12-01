#!/bin/bash
# Short-step smoke test for all v2 entry points on 500-label s0f1 (never used in paper).
set -u
REPO=/root/autodl-tmp/rankup_project/ssr_regression
PY=/root/autodl-tmp/rankup_project/envs/rankup/bin/python
A=/root/autodl-tmp/rankup_project
export SSR_ASSETS=$A
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MALLOC_ARENA_MAX=1
export SSR_V2_NAMESPACE=$A/m1_v2_final/_smoke
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p "$A/locks"
exec 8>"$A/locks/gpu0.lock"; flock 8
if [ ! -e /dev/nvidia0 ] || ! "$PY" -c 'import torch; assert torch.cuda.is_available()'; then echo 'BLOCKED: GPU unavailable' >&2; exit 2; fi
"$PY" -c "import sys; sys.path.insert(0, '$REPO/src/hdtm'); from initialization import resolve_init; resolve_init('uvr_v2','v2')"
for init in raw uvr_v2; do
B=$SSR_V2_NAMESPACE/lb500/init-${init}/target-gauss
mkdir -p "$B/teachers" "$B/fused" "$B/pretrain" "$B/students"
LOG=$SSR_V2_NAMESPACE/smoke.log
set -e
{
echo "[$(date '+%F %T')] smoke start"
for j in 0 1 2 3; do
  "$PY" "$REPO/src/hdtm/train_teacher_hist.py" --protocol v2 --budget 500 --seed 0 --fold 1 --j "$j" \
    --init "$init" --target gauss --steps 20 --readout-steps 2 --out "$B/teachers/B_s0_f1_j${j}.npz" \
    > "$B/teachers/B_s0_f1_j${j}.log" 2>&1
  echo "teacher $j ok"
done
"$PY" "$REPO/src/hdtm/make_fused_fold.py" --protocol v2 --budget 500 --seed 0 --fold 1 --init "$init" --target gauss \
  > "$B/fused/B_s0_f1.log" 2>&1
echo "fusion ok"
"$PY" "$REPO/src/baselines/train_hist.py" --protocol v2 --budget 500 --seed 0 --fold 1 --arm hs --init "$init" \
  --steps 10 --readout-steps 2 --out-dir "$B/students/hs_s0_f1" > "$B/students/hs_s0_f1.log" 2>&1
echo "H-S ok"
"$PY" "$REPO/src/hdtm/train_hdt.py" --protocol v2 --budget 500 --seed 0 --fold 1 --arm hdtm --init "$init" \
  --fused "$B/fused/B_s0_f1.npz" --steps 10 --readout-steps 2 --out-dir "$B/students/hdtm_s0_f1" \
  > "$B/students/hdtm_s0_f1.log" 2>&1
echo "HDT-M ok"
"$PY" "$REPO/src/hdtm/train_hdt.py" --protocol v2 --budget 500 --seed 0 --fold 1 --arm hdtd --init "$init" \
  --fused "$B/fused/B_s0_f1.npz" --steps 10 --readout-steps 2 --out-dir "$B/students/hdtd_s0_f1" \
  > "$B/students/hdtd_s0_f1.log" 2>&1
echo "HDT-D ok"
"$PY" "$REPO/src/hdtm/pretrain_vad_repr.py" --protocol v2 --budget 500 --seed 0 --fold 1 --mode pce --init "$init" \
  --out "$B/pretrain/pce_s0_f1.pth" > "$B/pretrain/pce_s0_f1.log" 2>&1
echo "P-CE pretrain ok"
"$PY" "$REPO/src/hdtm/train_hdt.py" --protocol v2 --budget 500 --seed 0 --fold 1 --arm hdtm --init "$init" \
  --fused "$B/fused/B_s0_f1.npz" --encoder-init "$B/pretrain/pce_s0_f1.pth" --steps 10 --readout-steps 2 \
  --out-dir "$B/students/pce_s0_f1" > "$B/students/pce_s0_f1.log" 2>&1
echo "P-CE student ok"
"$PY" "$REPO/scripts/vad_research/train_rankup3d_oof.py" --protocol v2 --budget 500 --seed 0 --fold 1 --init "$init" \
  --p1-steps 5 --steps 2 --out "$B/students/rankup3d_s0_f1" > "$B/students/rankup3d_s0_f1.log" 2>&1
echo "RankUp entry ok"
echo "[$(date '+%F %T')] smoke DONE"
} >> "$LOG" 2>&1
done
echo "smoke done: $LOG"
