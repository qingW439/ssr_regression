cd /root/autodl-tmp/rankup_project
tail -8 m1_v2_runs/m1_batch.log
for a in raw direct graph; do
  echo "== $a"
  tail -1 "m1_v2_runs/m1/${a}_s0_f0.log" 2>/dev/null
done
ls m1_v2_runs/m1/*/oof_predictions.parquet 2>/dev/null | wc -l
