#!/bin/bash
set -u
REPO=/root/autodl-tmp/rankup_project/ssr_regression
PY=/root/autodl-tmp/rankup_project/envs/rankup/bin/python
export SSR_ASSETS=/root/autodl-tmp/rankup_project
A=$SSR_ASSETS
CK=$A/m1_hdt_gate/pretrain; mkdir -p "$CK"
RUNS=$A/m1_hdt_runs
LOG=$RUNS/pvad_final.log
run_unit () {  # mode tag s f
  mode=$1; tag=$2; s=$3; f=$4
  ckpt=$CK/${tag}_s${s}_f${f}.pth
  if [ ! -f "$ckpt" ]; then
    echo "--- $(date) pretrain $tag s$s f$f"
    "$PY" "$REPO/src/hdtm/pretrain_vad_repr.py" --mode "$mode" --seed "$s" --fold "$f" --out "$ckpt" \
      > "$CK/${tag}_s${s}_f${f}.log" 2>&1 || { echo "PRETRAIN FAIL $tag $s $f"; return 0; }
  fi
  out=$RUNS/${tag}_s${s}_f${f}
  if [ -f "$out/readout.pth" ]; then echo "SKIP $tag s$s f$f"; return 0; fi
  echo "--- $(date) formal $tag s$s f$f"
  "$PY" "$REPO/src/hdtm/train_hdt.py" --arm hdtm --seed "$s" --fold "$f" --lam 0.25 \
    --fused "$A/m1_hdt_gate/fused/B_s${s}_f${f}.npz" --encoder-init "$ckpt" --out-dir "$out" \
    > "$RUNS/${tag}_s${s}_f${f}.log" 2>&1 || { echo "FORMAL FAIL $tag $s $f"; return 0; }
  echo "DONE $tag s$s f$f $(date)"
}
{
echo "=== $(date) start"
# 1) P-VAD fixed dev units
for unit in "0 1" "1 2" "2 3"; do set -- $unit; run_unit pvad pvadfix "$1" "$2"; done
# 2) P-CE formal: all 15, reuse the 3 existing
for s in 0 1 2; do for f in 0 1 2 3 4; do
  if [ -f "$RUNS/pce_s${s}_f${f}/readout.pth" ]; then echo "SKIP pce s$s f$f"; continue; fi
  run_unit pce pce "$s" "$f"
done; done
echo "=== $(date) ALL DONE"
} >> "$LOG" 2>&1
