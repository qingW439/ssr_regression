#!/bin/bash
set -u
REPO=/root/autodl-tmp/rankup_project/ssr_regression
PY=/root/autodl-tmp/rankup_project/envs/rankup/bin/python
export SSR_ASSETS=/root/autodl-tmp/rankup_project
A=$SSR_ASSETS
CK=$A/m1_hdt_gate/pretrain; mkdir -p "$CK"
RUNS=$A/m1_hdt_runs
LOG=$RUNS/pvad.log
{
for unit in "0 1" "1 2" "2 3"; do
  set -- $unit; s=$1; f=$2
  for mode in pce pvad; do
    ckpt=$CK/${mode}_s${s}_f${f}.pth
    if [ ! -f "$ckpt" ]; then
      echo "--- $(date) pretrain $mode s$s f$f"
      "$PY" "$REPO/src/hdtm/pretrain_vad_repr.py" --mode "$mode" --seed "$s" --fold "$f" --out "$ckpt" \
        > "$CK/${mode}_s${s}_f${f}.log" 2>&1 || { echo "PRETRAIN FAIL $mode $s $f"; continue; }
    fi
    out=$RUNS/${mode}_s${s}_f${f}
    if [ -f "$out/readout.pth" ]; then echo "SKIP $mode s$s f$f"; continue; fi
    echo "--- $(date) formal $mode s$s f$f"
    "$PY" "$REPO/src/hdtm/train_hdt.py" --arm hdtm --seed "$s" --fold "$f" --lam 0.25 \
      --fused "$A/m1_hdt_gate/fused/B_s${s}_f${f}.npz" --encoder-init "$ckpt" --out-dir "$out" \
      > "$RUNS/${mode}_s${s}_f${f}.log" 2>&1 || { echo "FORMAL FAIL $mode $s $f"; continue; }
    echo "DONE $mode s$s f$f $(date)"
  done
done
echo "PVAD DEV DONE $(date)"
} >> "$LOG" 2>&1
