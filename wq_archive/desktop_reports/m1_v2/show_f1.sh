cd /root/autodl-tmp/rankup_project
for a in off raw direct graph perm; do
  f="m1_v2_runs/m1/${a}_s0_f1/result.json"
  if [ -f "$f" ]; then
    envs/rankup/bin/python - "$f" "$a" <<'PY'
import json,sys
d=json.load(open(sys.argv[1]))
print(sys.argv[2], 'base', round(d['base_metrics']['mae'],6), 'readout', round(d['metrics']['mae'],6),
      'ccc', round(d['metrics']['ccc'],4), 'sd', round(d['metrics']['sd_ratio'],3))
PY
  fi
done
