cd /root/autodl-tmp/rankup_project
date
echo '== scheduler =='
ps -o pid,ppid,sid,pgid,etime,cmd -p 42402 || true
pgrep -af 'run_m1_formal' || true
echo '== count by arm =='
for a in off raw direct graph; do
  n=$(ls m1_v2_runs/m1/${a}_s*_f*/oof_predictions.parquet 2>/dev/null | wc -l)
  echo "$a $n"
done
echo '== missing =='
for a in off raw direct graph; do
  for s in 0 1 2; do
    for f in 0 1 2 3 4; do
      if [ ! -f "m1_v2_runs/m1/${a}_s${s}_f${f}/oof_predictions.parquet" ]; then
        echo "$a $s $f"
      fi
    done
  done
done
echo '== off_s2_f0 result =='
envs/rankup/bin/python - <<'PY'
import json
d=json.load(open('m1_v2_runs/m1/off_s2_f0/result.json'))
print(d['arm'], d['seed'], d['fold'], round(d['base_metrics']['mae'],6), round(d['metrics']['mae'],6))
PY
