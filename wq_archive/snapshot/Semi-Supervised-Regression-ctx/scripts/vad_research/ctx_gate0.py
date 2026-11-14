#!/usr/bin/env python3
"""Gate 0 for contextual unlabeled text (RESEARCH_0003).

Frozen UVR-SimCSE mean-pooled embeddings + ridge readout only.
No DEV/TEST; no holdout labels used for fitting/selection.
"""
import json, re, sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from transformers import AutoModel, AutoTokenizer

ROOT = Path('/root/autodl-tmp/rankup_project')
DATA = ROOT / 'data/emobank_processed/lb500_s0'
MAN = ROOT / 'Semi-Supervised-Regression-avrrc/outputs/p0/fold_manifest.json'
PRE = ROOT / 'pretrained/roberta-base-simcse'
OUT = Path('/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-ctx/outputs/ctx')

sys.path.insert(0, str(ROOT / 'Semi-Supervised-Regression-comp2'))
from scripts.emobank.train_emobank_supervised import metric_report  # noqa: E402

DIMS = ('V', 'A', 'D')

def parse_id(i):
    m = re.match(r'^(.*)_(\d+)_(\d+)$', i)
    return (m.group(1), int(m.group(2)), int(m.group(3))) if m else None

def norm(x):
    x = np.asarray(x, np.float32)
    return x / np.clip(np.linalg.norm(x, axis=1, keepdims=True), 1e-8, None)

@torch.no_grad()
def encode(model, tok, texts, dev, bs=32, max_len=128):
    out = []
    for i in range(0, len(texts), bs):
        b = tok(texts[i:i+bs], padding=True, truncation=True, max_length=max_len, return_tensors='pt')
        b = {k: v.to(dev) for k, v in b.items()}
        h = model(**b).last_hidden_state
        m = b['attention_mask'].unsqueeze(-1).float()
        out.append(((h * m).sum(1) / m.sum(1).clamp_min(1e-6)).cpu().numpy())
    return np.concatenate(out)

def metrics(y, p):
    m = metric_report(y, p)
    return {
        'mae': float(m['macro_mae_original_scale']),
        'pearson': float(np.mean([m[d]['pearson'] for d in DIMS])),
        'ccc': float(np.mean([m[d]['ccc'] for d in DIMS])),
        'r2': float(np.mean([m[d]['r2'] for d in DIMS])),
        'per_dim': {d: {k: float(m[d][k]) for k in ('mae', 'pearson', 'ccc', 'r2')} for d in DIMS},
    }

def fit_eval(Xtr, Ytr, Xte, Yte):
    # alpha chosen by 5-fold CV on the 400 training rows only, shared across dims
    alphas = [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0]
    kf = KFold(n_splits=5, shuffle=True, random_state=0)
    best_a, best_loss = None, 1e9
    for a in alphas:
        err = []
        for tr, va in kf.split(Xtr):
            r = Ridge(alpha=a)
            r.fit(Xtr[tr], Ytr[tr])
            err.append(np.abs(r.predict(Xtr[va]) - Ytr[va]).mean())
        e = float(np.mean(err))
        if e < best_loss:
            best_loss, best_a = e, a
    r = Ridge(alpha=best_a)
    r.fit(Xtr, Ytr)
    return r.predict(Xte), best_a

def main():
    torch.manual_seed(0)
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    lb = pd.read_parquet(DATA / 'train_lb.parquet')
    ulb = pd.read_parquet(DATA / 'train_ulb.parquet')
    man = json.loads(MAN.read_text())
    hold = set(man['fold_ids']['0'])
    train_ids = set(lb['id']) - hold
    lb_train = lb[lb['id'].isin(train_ids)].reset_index(drop=True)
    lb_hold = lb[lb['id'].isin(hold)].reset_index(drop=True)

    # span-ordered pool: all texts (needed to locate neighbours), context pool = unlabeled only
    rows = []
    for _, r in lb.iterrows():
        p = parse_id(r['id'])
        if p: rows.append({'id': r['id'], 'text': r['text'], 'doc': p[0], 'start': p[1], 'end': p[2], 'labeled': True})
    for _, r in ulb.iterrows():
        p = parse_id(r['id'])
        if p: rows.append({'id': r['id'], 'text': r['text'], 'doc': p[0], 'start': p[1], 'end': p[2], 'labeled': False})
    df = pd.DataFrame(rows).sort_values(['doc', 'start'])
    by_doc = {d: g.reset_index(drop=True) for d, g in df.groupby('doc')}
    ulb_ids = set(ulb['id'])

    def ctx_for(row, pool_ids, max_gap=512):
        g = by_doc[row['doc']]
        i = g.index[g['id'] == row['id']][0]
        out = {}
        for side, rng in (('prev', range(i-1, -1, -1)), ('next', range(i+1, len(g)))):
            out[side] = None
            for j in rng:
                n = g.iloc[j]
                if n['id'] not in pool_ids:
                    continue
                gap = abs(int(n['start']) - int(row['end'])) if side == 'next' else abs(int(row['start']) - int(n['end']))
                if gap <= max_gap:
                    out[side] = n['text']
                break
        return out

    targets = pd.concat([lb_train, lb_hold], ignore_index=True)
    meta = df.set_index('id', drop=False)
    ctx = {}
    for tid in targets['id']:
        if tid in meta.index:
            ctx[tid] = ctx_for(meta.loc[tid], ulb_ids)
        else:
            ctx[tid] = {'prev': None, 'next': None}

    # deterministic random-context control: same context texts but permuted across target docs
    rng = np.random.RandomState(20261105)
    ids = targets['id'].tolist()
    perm = rng.permutation(len(ids))
    rand_ctx = {}
    for k, i in enumerate(ids):
        j = perm[k]
        # find a permuted target whose context is complete and from a different document
        for _ in range(50):
            src = ids[j]
            if src.split('_')[0] != i.split('_')[0] and ctx[src]['prev'] and ctx[src]['next']:
                rand_ctx[i] = ctx[src]
                break
            j = (j + 1) % len(ids)
        else:
            rand_ctx[i] = {'prev': ctx[i]['prev'] or '', 'next': ctx[i]['next'] or ''}

    model = AutoModel.from_pretrained(str(PRE), local_files_only=True, trust_remote_code=False).to(dev).eval()
    tok = AutoTokenizer.from_pretrained(str(PRE), local_files_only=True, use_fast=True)

    texts = targets['text'].tolist()
    prevs = [ctx[i]['prev'] or '' for i in ids]
    nexts = [ctx[i]['next'] or '' for i in ids]
    rprevs = [rand_ctx[i]['prev'] or '' for i in ids]
    rnexts = [rand_ctx[i]['next'] or '' for i in ids]
    print('encoding', len(texts), 'targets + contexts', flush=True)
    T = norm(encode(model, tok, texts, dev))
    P = norm(encode(model, tok, prevs, dev))
    N = norm(encode(model, tok, nexts, dev))
    RP = norm(encode(model, tok, rprevs, dev))
    RN = norm(encode(model, tok, rnexts, dev))
    print('encoded', T.shape, flush=True)

    ntr = len(lb_train)
    Y = targets[['V_norm', 'A_norm', 'D_norm']].to_numpy(np.float32)
    Ytr, Yte = Y[:ntr], Y[ntr:]
    feats = {
        'target': T,
        'target+prev+next': np.concatenate([T, P, N], 1),
        'target+diff': np.concatenate([T, P - T, N - T], 1),
        'target+prod': np.concatenate([T, T * P, T * N], 1),
        'context_only': np.concatenate([P, N], 1),
        'target+mean_ctx': np.concatenate([T, (P + N) / 2], 1),
        'target+rand_prev+rand_next': np.concatenate([T, RP, RN], 1),
        'target+rand_diff': np.concatenate([T, RP - T, RN - T], 1),
    }
    results = {}
    for name, X in feats.items():
        pred, alpha = fit_eval(X[:ntr], Ytr, X[ntr:], Yte)
        results[name] = {'alpha': alpha, **metrics(Yte, pred)}
        print(name, round(results[name]['mae'], 6), round(results[name]['ccc'], 4),
              round(results[name]['r2'], 4), 'alpha', alpha, flush=True)

    # context coverage
    results['_coverage'] = {
        'n_train': int(ntr), 'n_holdout': int(len(lb_hold)),
        'train_both': int(sum(bool(ctx[i]['prev']) and bool(ctx[i]['next']) for i in train_ids)),
        'holdout_both': int(sum(bool(ctx[i]['prev']) and bool(ctx[i]['next']) for i in hold)),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'ctx_gate0.json').write_text(json.dumps(results, indent=2) + '\n')
    print('WROTE', OUT / 'ctx_gate0.json')

if __name__ == '__main__':
    main()
