#!/usr/bin/env python3
"""Audit same-ID alignment across formal M1 units, manifests, labels, and Dev."""
import json
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path('/root/autodl-tmp/rankup_project'); DATA = ROOT/'data/emobank_processed'
AV = ROOT/'Semi-Supervised-Regression-avrrc/outputs'; A = ROOT/'m1_v2_assets'
DIMS = ('V','A','D')

def main():
    dev = pd.read_parquet(DATA/'dev_gold.parquet')
    dev_ids = set(dev['id'])
    total = 0; bad = []; per_seed = {}
    for s in (0,1,2):
        lb = pd.read_parquet(DATA/f'lb500_s{s}/train_lb.parquet')
        lb = lb.set_index('id')
        man = json.loads((AV/('p0' if s==0 else f'p0_s{s}')/'fold_manifest.json').read_text())
        all_ids = []
        for f in range(5):
            hold = set(man['fold_ids'][str(f)])
            for arm in ('off','raw','direct','graph'):
                p = ROOT/f'm1_v2_runs/m1/{arm}_s{s}_f{f}/oof_predictions.parquet'
                if not p.exists(): continue
                d = pd.read_parquet(p); total += 1
                ids = list(d['id'])
                if len(ids) != 100 or len(set(ids)) != 100:
                    bad.append((arm,s,f,'n_or_dup',len(ids),len(set(ids))))
                if set(ids) != hold:
                    bad.append((arm,s,f,'id_mismatch',len(set(ids)&hold),len(hold)))
                if set(ids) & dev_ids:
                    bad.append((arm,s,f,'dev_overlap',len(set(ids)&dev_ids)))
                # label match
                y = d[['y_V','y_A','y_D']].to_numpy()
                yref = lb.loc[ids, ['V_norm','A_norm','D_norm']].to_numpy()
                if not np.allclose(y, yref, atol=1e-6):
                    bad.append((arm,s,f,'label_mismatch'))
                # finite predictions
                for c in ('base_V','base_A','base_D','raw_V','raw_A','raw_D'):
                    if not np.isfinite(d[c]).all():
                        bad.append((arm,s,f,f'nonfinite_{c}'))
                all_ids.extend(ids)
        per_seed[s] = {'union': len(set(all_ids)), 'n': len(all_ids)}
    print('units_checked', total)
    print('per_seed', per_seed)
    print('bad', len(bad))
    for b in bad[:20]: print(b)
    (A/'id_audit.json').write_text(json.dumps({'units_checked': total, 'per_seed': per_seed,
                                               'bad': bad}, indent=2) + '\n')

if __name__ == '__main__':
    main()
