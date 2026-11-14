import json
import pandas as pd

ROOT = '/root/autodl-tmp/rankup_project'
MAN = f'{ROOT}/Semi-Supervised-Regression-m1-validity-v2/docs/m1/M1_TARGET_UTILITY_VALIDITY_V2_RUN_MANIFEST.json'
m = json.load(open(MAN))
s = m['split']
lb = pd.read_parquet(f'{ROOT}/data/emobank_processed/lb500_s0/train_lb.parquet')
ids = set(lb['id'])
fit, meta, probe = set(s['fit_320_ids']), set(s['meta_80_ids']), set(s['probe_100_ids'])
print('lb rows', len(lb))
print('subsets', fit <= ids, meta <= ids, probe <= ids)
print('overlaps', len(fit & meta), len(fit & probe), len(meta & probe), 'union', len(fit | meta | probe))
print('src hash', m['source_sha256'])
print('input sha', m['input_sha256'])
