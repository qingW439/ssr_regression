import json
import torch
import pandas as pd

ROOT = '/root/autodl-tmp/rankup_project'
MAN = f'{ROOT}/Semi-Supervised-Regression-m1-validity-v2/docs/m1/M1_TARGET_UTILITY_VALIDITY_V2_RUN_MANIFEST.json'
m = json.load(open(MAN))
s = m['split']
for k in ('fit_320_ids', 'meta_80_ids', 'probe_100_ids'):
    v = s[k]
    print(k, len(v), v[:3])
print('hash fields', {k: s[k] for k in s if 'sha256' in k})
d = torch.load(f'{ROOT}/Semi-Supervised-Regression-m1-validity-v2/saved_models/vad_research/m1_target_validity_v2/reference_320_only.pth',
               map_location='cpu', weights_only=False)
print('ckpt type', type(d), 'keys', list(d.keys()))
for k, v in d.items():
    if k != 'model':
        print(' ', k, type(v).__name__, (list(v.keys())[:6] if isinstance(v, dict) else v))
lb = pd.read_parquet(f'{ROOT}/data/emobank_processed/lb500_s0/train_lb.parquet')
ids = set(lb['id'])
fit, meta, probe = set(s['fit_320_ids']), set(s['meta_80_ids']), set(s['probe_100_ids'])
print('lb rows', len(lb))
print('subsets', fit <= ids, meta <= ids, probe <= ids)
print('overlaps', len(fit & meta), len(fit & probe), len(meta & probe), 'union', len(fit | meta | probe))
