cd /root/autodl-tmp/rankup_project
for f in 2 3 4; do
  echo "== f$f"
  envs/rankup/bin/python - "m1_v2_assets/targets/B_s0_f${f}.json" <<'PY'
import json,sys
d=json.load(open(sys.argv[1]))
print('coverage',round(d['graph_coverage'],4),'dup',d['n_dup_text'])
print('resid_sd',[round(x,4) for x in d['resid_sd']])
print('raw sd',[round(x,4) for x in d['target_stats']['raw']['sd']])
print('direct sd',[round(x,4) for x in d['target_stats']['direct']['sd']])
print('graph sd',[round(x,4) for x in d['target_stats']['graph']['sd']])
print('graph-raw corr',{k:round(v,4) for k,v in d['raw_graph_corr'].items()})
print('changed',{k:round(v,4) for k,v in d['changed_frac'].items()})
PY
done
