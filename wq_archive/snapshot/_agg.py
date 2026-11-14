import os, json, csv, math

ROOT = '/root/autodl-tmp/rankup_project'
out = '/root/autodl-tmp/rankup_project/_agg_experiments.csv'

rows = []
for dirpath, dirs, files in os.walk(ROOT):
    dirs[:] = [d for d in dirs if d not in ('__pycache__', '.git', 'pretrained', 'third_party', 'downloads', 'node_modules', '.cache')]
    for fn in files:
        if fn not in ('dev_metrics_best.json', 'metrics.json', 'audit_report.json'):
            continue
        p = os.path.join(dirpath, fn)
        try:
            d = json.load(open(p, encoding='utf-8'))
        except Exception:
            try:
                d = json.load(open(p))
            except Exception:
                continue
        m = d.get('metrics') or d.get('best_metrics') or {}
        if not isinstance(m, dict):
            continue
        def g(dim, key):
            v = m.get(dim)
            if isinstance(v, dict):
                return v.get(key)
            return None
        macro = m.get('macro_mae_original_scale', m.get('macro_mae'))
        row = {
            'path': p.replace(ROOT + '/', ''),
            'file': fn,
            'step': d.get('step', ''),
            'macro_mae': macro,
            'V_mae': g('V', 'mae'), 'A_mae': g('A', 'mae'), 'D_mae': g('D', 'mae'),
            'V_ccc': g('V', 'ccc'), 'A_ccc': g('A', 'ccc'), 'D_ccc': g('D', 'ccc'),
            'V_r2': g('V', 'r2'), 'A_r2': g('A', 'r2'), 'D_r2': g('D', 'r2'),
            'V_pearson': g('V', 'pearson'), 'A_pearson': g('A', 'pearson'), 'D_pearson': g('D', 'pearson'),
        }
        cc = [row['V_ccc'], row['A_ccc'], row['D_ccc']]
        if all(isinstance(x, (int, float)) for x in cc):
            row['macro_ccc'] = sum(cc) / 3
        r2 = [row['V_r2'], row['A_r2'], row['D_r2']]
        if all(isinstance(x, (int, float)) for x in r2):
            row['macro_r2'] = sum(r2) / 3
        st = d.get('stats') or {}
        for dim in ('V', 'A', 'D'):
            s = st.get(dim) or {}
            if s.get('pred_std') is not None and s.get('gold_std'):
                row[dim + '_std_ratio'] = s['pred_std'] / s['gold_std']
        rows.append(row)

fields = ['path', 'file', 'step', 'macro_mae', 'V_mae', 'A_mae', 'D_mae',
          'macro_ccc', 'V_ccc', 'A_ccc', 'D_ccc', 'macro_r2', 'V_r2', 'A_r2', 'D_r2',
          'V_pearson', 'A_pearson', 'D_pearson', 'V_std_ratio', 'A_std_ratio', 'D_std_ratio']
rows.sort(key=lambda r: (str(r['macro_mae'])))
with open(out, 'w', newline='', encoding='utf-8') as f:
    w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
    w.writeheader()
    for r in rows:
        w.writerow(r)

print('rows:', len(rows))
for r in rows:
    if r['macro_mae'] is not None:
        print(f"{r['macro_mae']:.6f}  {r['path']}")
