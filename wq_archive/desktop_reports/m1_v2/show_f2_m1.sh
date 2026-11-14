cd /root/autodl-tmp/rankup_project
for a in off raw direct graph; do
  f="m1_v2_runs/m1/${a}_s0_f2/result.json"
  if [ -f "$f" ]; then
    envs/rankup/bin/python - "$f" "$a" <<'PY'
import json,sys
d=json.load(open(sys.argv[1])); m=d['metrics']; b=d['base_metrics']
print('%-7s base=%.6f ro=%.6f ccc=%.4f sd=%.3f mid=%.5f tail=%.5f V=%.5f A=%.5f D=%.5f'%(
 sys.argv[2],b['mae'],m['mae'],m['ccc'],m['sd_ratio'],m['mid_mae'],m['tail_mae'],
 m['per_dim']['V']['mae'],m['per_dim']['A']['mae'],m['per_dim']['D']['mae']))
PY
  fi
done
