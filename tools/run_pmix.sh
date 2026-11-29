#!/bin/bash
# Unified P-Mix / P-CE entry.  mode: front | interleaved
set -u
MODE=${1:?mode}; S=${2:?seed}; F=${3:?fold}
REPO=/root/autodl-tmp/rankup_project/ssr_regression
PY=/root/autodl-tmp/rankup_project/envs/rankup/bin/python
export SSR_ASSETS=/root/autodl-tmp/rankup_project
A=$SSR_ASSETS
CK=$A/m1_hdt_gate/pretrain; mkdir -p "$CK"
case "$MODE" in
  front)
    ckpt=$CK/front_s${S}_f${F}.pth
    if [ ! -f "$ckpt" ]; then
      "$PY" "$REPO/src/hdtm/pretrain_vad_repr.py" --mode pce --seed "$S" --fold "$F" --out "$ckpt" \
        > "$CK/front_s${S}_f${F}.log" 2>&1 || exit 2
    fi
    "$PY" "$REPO/src/hdtm/train_hdt.py" --arm hdtm --seed "$S" --fold "$F" --lam 0.25 \
      --fused "$A/m1_hdt_gate/fused/B_s${S}_f${F}.npz" --encoder-init "$ckpt" \
      --out-dir "$A/m1_hdt_runs/front_s${S}_f${F}"
    ;;
  interleaved)
    "$PY" "$REPO/src/hdtm/train_pmix.py" --seed "$S" --fold "$F" \
      --out-dir "$A/m1_hdt_runs/pmix_s${S}_f${F}"
    ;;
  *) echo "unknown mode $MODE"; exit 2 ;;
esac
