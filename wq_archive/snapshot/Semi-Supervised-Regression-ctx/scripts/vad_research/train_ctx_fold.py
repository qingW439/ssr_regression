#!/usr/bin/env python3
"""RESEARCH_0003 CxT bounded GPU pilot: one seed0/fold0 branch.

Starts from the frozen UVR-SimCSE supervised base (1600 steps) and runs 96
additional pure-supervised steps (lambda_u = 0).  The only difference between
arms is the input context:

  none   : target sentence only (matched pure-supervision control)
  real   : target + nearest previous/next UNLABELED sentence in the same document
  random : target + previous/next sentences from another document (negative control)

No DEV/TEST access.  Holdout labels are used only to write the OOF prediction file.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer

ROOT = Path('/root/autodl-tmp/rankup_project')
REPO = ROOT / 'Semi-Supervised-Regression-comp2'
sys.path.insert(0, str(REPO))
from semilearn.datasets.nlp_datasets.emobank import NORM_COLUMNS, read_gold  # noqa: E402
from scripts.vad_research.train_roberta_vad_supervised import (  # noqa: E402
    RobertaVADRegressor, set_seed,
)
from scripts.vad_research.train_acvr import (  # noqa: E402
    encode, knn_calibrate, predict_texts,
)
from scripts.emobank.train_emobank_supervised import metric_report  # noqa: E402

DIMS = ('V', 'A', 'D')


def parse_id(i: str):
    m = re.match(r'^(.*)_(\d+)_(\d+)$', i)
    return (m.group(1), int(m.group(2)), int(m.group(3))) if m else None


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


class CtxData(Dataset):
    def __init__(self, ids, texts, y):
        self.ids = list(ids)
        self.texts = list(texts)
        self.y = np.asarray(y, np.float32)

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        return self.texts[i], self.y[i], self.ids[i]


def collate(tok, max_len=128):
    def f(batch):
        texts = [x[0] for x in batch]
        y = torch.tensor(np.stack([x[1] for x in batch]), dtype=torch.float32)
        ids = [x[2] for x in batch]
        enc = tok(texts, padding=True, truncation=True, max_length=max_len, return_tensors='pt')
        return enc, y, ids
    return f


def build_contexts(lb, ulb, hold_ids, mode, seed=20261105, max_gap=512):
    """Return {target_id: {'prev': str|None, 'next': str|None, 'doc': str}}.

    The neighbour pool is strictly the unlabeled sentences (no VAD labels).
    """
    rows = []
    for _, r in lb.iterrows():
        p = parse_id(r['id'])
        if p:
            rows.append({'id': r['id'], 'text': r['text'], 'doc': p[0],
                         'start': p[1], 'end': p[2], 'labeled': True})
    for _, r in ulb.iterrows():
        p = parse_id(r['id'])
        if p:
            rows.append({'id': r['id'], 'text': r['text'], 'doc': p[0],
                         'start': p[1], 'end': p[2], 'labeled': False})
    df = pd.DataFrame(rows).sort_values(['doc', 'start'])
    by_doc = {d: g.reset_index(drop=True) for d, g in df.groupby('doc')}
    ulb_ids = set(ulb['id'])
    meta = df.set_index('id', drop=False)
    targets = pd.concat([lb[~lb['id'].isin(hold_ids)], lb[lb['id'].isin(hold_ids)]],
                        ignore_index=True)

    def ctx_for(row):
        g = by_doc[row['doc']]
        i = g.index[g['id'] == row['id']][0]
        out = {'prev': None, 'next': None, 'doc': row['doc']}
        for side, rng in (('prev', range(i - 1, -1, -1)), ('next', range(i + 1, len(g)))):
            for j in rng:
                n = g.iloc[j]
                if n['id'] not in ulb_ids:
                    continue
                gap = (abs(int(n['start']) - int(row['end'])) if side == 'next'
                       else abs(int(row['start']) - int(n['end'])))
                if gap <= max_gap:
                    out[side] = n['text']
                break
        return out

    ctx = {}
    for tid in targets['id']:
        if tid in meta.index:
            ctx[tid] = ctx_for(meta.loc[tid])
        else:
            ctx[tid] = {'prev': None, 'next': None, 'doc': ''}

    if mode == 'random':
        ids = targets['id'].tolist()
        rng = np.random.RandomState(seed)
        perm = rng.permutation(len(ids))
        out = {}
        for k, tid in enumerate(ids):
            src_ctx = None
            for _ in range(100):
                src = ids[perm[k]]
                if src != tid and ctx[src]['doc'] != ctx[tid]['doc'] and ctx[src]['prev'] and ctx[src]['next']:
                    src_ctx = ctx[src]
                    break
                k = (k + 1) % len(ids)
            if src_ctx is None:
                src_ctx = {'prev': None, 'next': None, 'doc': 'random-fallback'}
            out[tid] = {'prev': src_ctx['prev'], 'next': src_ctx['next'], 'doc': src_ctx['doc']}
        ctx = out
    return ctx, targets


def make_input(target, c, mode):
    if mode == 'none':
        return target
    parts = [target]
    if c.get('prev'):
        parts.append(c['prev'])
    if c.get('next'):
        parts.append(c['next'])
    return ' </s> '.join(parts)


def metrics(y, p):
    m = metric_report(y, p)
    return {
        'macro_mae': float(m['macro_mae_original_scale']),
        'macro_pearson': float(np.mean([m[d]['pearson'] for d in DIMS])),
        'macro_ccc': float(np.mean([m[d]['ccc'] for d in DIMS])),
        'macro_r2': float(np.mean([m[d]['r2'] for d in DIMS])),
        'per_dim': {d: {k: float(m[d][k]) for k in ('mae', 'pearson', 'ccc', 'r2')} for d in DIMS},
        'pred_std': {d: float(p[:, i].std()) for i, d in enumerate(DIMS)},
        'true_std': {d: float(y[:, i].std()) for i, d in enumerate(DIMS)},
        'mean_bias': {d: float((p[:, i] - y[:, i]).mean()) for i, d in enumerate(DIMS)},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--fold', type=int, default=0)
    ap.add_argument('--manifest', type=Path, required=True)
    ap.add_argument('--data-seed', type=int, default=0, choices=(0, 1, 2))
    ap.add_argument('--data-root', type=Path, default=ROOT / 'data/emobank_processed')
    ap.add_argument('--pretrain-path', type=Path, default=ROOT / 'pretrained/roberta-base-simcse')
    ap.add_argument('--base-ckpt', type=Path, required=True)
    ap.add_argument('--out-dir', type=Path, required=True)
    ap.add_argument('--context', choices=('none', 'real', 'random'), required=True)
    ap.add_argument('--steps', type=int, default=96)
    ap.add_argument('--batch-size', type=int, default=16)
    ap.add_argument('--lr', type=float, default=5e-6)
    ap.add_argument('--weight-decay', type=float, default=0.01)
    ap.add_argument('--clip-grad-norm', type=float, default=1.0)
    ap.add_argument('--max-length', type=int, default=128)
    ap.add_argument('--device', default='cuda')
    a = ap.parse_args()

    if a.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but not available')
    dev = torch.device(a.device if torch.cuda.is_available() else 'cpu')
    out = a.out_dir.resolve()
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f'Refusing to overwrite nonempty output: {out}')
    out.mkdir(parents=True, exist_ok=True)
    set_seed(a.fold)

    split_dir = a.data_root / f'lb500_s{a.data_seed}'
    lb = read_gold(split_dir / 'train_lb.parquet', expected_n=500)
    ulb = pd.read_parquet(split_dir / 'train_ulb.parquet')
    man = json.loads(a.manifest.read_text())
    hold_ids = man['fold_ids'][str(a.fold)]
    train_ids = [i for i in lb['id'] if i not in set(hold_ids)]
    if len(hold_ids) != 100 or len(train_ids) != 400:
        raise ValueError('bad fold sizes')
    if set(train_ids) & set(hold_ids):
        raise ValueError('held-out ids leaked into training ids')
    lb_train = lb[lb['id'].isin(train_ids)].reset_index(drop=True)
    lb_hold = lb[lb['id'].isin(hold_ids)].reset_index(drop=True)
    y_train = lb_train.loc[:, list(NORM_COLUMNS)].to_numpy(np.float32)
    y_hold = lb_hold.loc[:, list(NORM_COLUMNS)].to_numpy(np.float32)

    ctx, _ = build_contexts(lb, ulb, set(hold_ids), a.context)
    texts_train = [make_input(t, ctx[i], a.context) for i, t in zip(lb_train['id'], lb_train['text'])]
    texts_hold = [make_input(t, ctx[i], a.context) for i, t in zip(lb_hold['id'], lb_hold['text'])]

    tok = AutoTokenizer.from_pretrained(str(a.pretrain_path), local_files_only=True, use_fast=True)
    model = RobertaVADRegressor(str(a.pretrain_path), dropout=0.1, offline=True).to(dev)
    ck = torch.load(a.base_ckpt, map_location='cpu', weights_only=False)
    model.load_state_dict(ck['model'], strict=True)
    print(f'[base] loaded {a.base_ckpt} steps={ck.get("steps")} lr={ck.get("lr")}', flush=True)

    ds = CtxData(lb_train['id'].tolist(), texts_train, y_train)
    dl = DataLoader(ds, batch_size=a.batch_size, shuffle=True,
                    collate_fn=collate(tok, a.max_length),
                    generator=torch.Generator().manual_seed(17_000 + a.fold))
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    it = iter(dl)
    losses = []
    for step in range(a.steps):
        try:
            b, y, _ = next(it)
        except StopIteration:
            it = iter(DataLoader(ds, batch_size=a.batch_size, shuffle=True,
                                 collate_fn=collate(tok, a.max_length),
                                 generator=torch.Generator().manual_seed(17_000 + a.fold + step + 1)))
            b, y, _ = next(it)
        b = {k: v.to(dev) for k, v in b.items()}
        y = y.to(dev)
        model.train()
        pred = model(**b)
        loss = F.l1_loss(pred, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if a.clip_grad_norm > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), a.clip_grad_norm)
        opt.step()
        losses.append(float(loss.detach()))
        if (step + 1) % 16 == 0 or step == 0:
            print(f'step {step + 1}/{a.steps} loss={losses[-1]:.6f}', flush=True)

    # held-out raw predictions (same input format as the arm)
    model.eval()
    hs = CtxData(lb_hold['id'].tolist(), texts_hold, y_hold)
    hdl = DataLoader(hs, batch_size=32, shuffle=False, collate_fn=collate(tok, a.max_length))
    raw_h, ids_h = [], []
    with torch.inference_mode():
        for b, y, bid in hdl:
            b = {k: v.to(dev) for k, v in b.items()}
            raw_h.append(model(**b).float().cpu())
            ids_h.extend(bid)
    raw_h = torch.cat(raw_h).numpy()
    y_h = y_hold

    # Existing VRR post-processing, applied identically to every arm on target-only text.
    l_feat = encode(model.encoder, lb_train['text'].tolist(), tok, dev).to(dev)
    hold_feat = encode(model.encoder, lb_hold['text'].tolist(), tok, dev).to(dev)
    raw_ulb = predict_texts(model, ulb['text'].tolist(), tok, dev, bs=64)
    mu_ulb = raw_ulb.mean(0).to(dev)
    q = knn_calibrate(torch.tensor(raw_h, device=dev), hold_feat, l_feat,
                      torch.tensor(y_train, device=dev), 20, 0.1, 0.4, 0.3)
    q = mu_ulb + (q - mu_ulb) * 1.2
    vrr_h = q.cpu().numpy()

    df = pd.DataFrame({'id': ids_h, 'fold': a.fold})
    for j, d in enumerate(DIMS):
        df[f'y_{d}'] = y_h[:, j]
        df[f'raw_{d}'] = raw_h[:, j]
        df[f'vrr_{d}'] = vrr_h[:, j]
    df.to_parquet(out / 'oof_predictions.parquet', index=False)

    res = {
        'context': a.context,
        'fold': a.fold,
        'data_seed': a.data_seed,
        'n': int(len(df)),
        'raw': metrics(y_h, raw_h),
        'vrr': metrics(y_h, vrr_h),
        'loss_first': losses[0] if losses else None,
        'loss_last': losses[-1] if losses else None,
        'coverage': {
            'train_prev': int(sum(bool(ctx[i]['prev']) for i in train_ids)),
            'train_next': int(sum(bool(ctx[i]['next']) for i in train_ids)),
            'train_both': int(sum(bool(ctx[i]['prev']) and bool(ctx[i]['next']) for i in train_ids)),
            'holdout_prev': int(sum(bool(ctx[i]['prev']) for i in hold_ids)),
            'holdout_next': int(sum(bool(ctx[i]['next']) for i in hold_ids)),
            'holdout_both': int(sum(bool(ctx[i]['prev']) and bool(ctx[i]['next']) for i in hold_ids)),
        },
        'context_pool': 'unlabeled_only_7562',
        'input_format': 'target </s> prev </s> next, truncation 128, target first',
        'base_ckpt': str(a.base_ckpt),
        'base_ckpt_sha256': sha256_file(a.base_ckpt),
        'script_sha256': sha256_file(Path(__file__)),
        'prereg_sha256': sha256_file(ROOT / 'Semi-Supervised-Regression-ctx/docs/M1_CTX_PREREG_20261105.md'),
        'holdout_labels_used_in_training': False,
        'dev_read': False,
        'test_read': False,
    }
    (out / 'ctx_metrics.json').write_text(json.dumps(res, indent=2) + '\n')
    (out / 'run_config.json').write_text(json.dumps({
        **vars(a), 'device': str(dev), 'context_pool': 'unlabeled_only_7562',
        'fold': a.fold, 'train_ids_sha256': hashlib.sha256('\n'.join(train_ids).encode()).hexdigest(),
        'holdout_ids_sha256': hashlib.sha256('\n'.join(hold_ids).encode()).hexdigest(),
        'losses': losses,
    }, indent=2, default=str) + '\n')
    (out / 'label_isolation.json').write_text(json.dumps({
        'fold': a.fold, 'train_n': len(lb_train), 'holdout_n': len(lb_hold),
        'train_holdout_overlap': len(set(train_ids) & set(hold_ids)),
        'holdout_labels_used_in_training': False,
        'raw_csv_read': False, 'dev_read': False, 'test_read': False,
        'context_neighbors_use_labels': False,
        'context_pool': 'unlabeled train_ulb only',
    }, indent=2) + '\n')
    print(json.dumps({'context': a.context, 'raw': res['raw'], 'vrr': res['vrr']}, indent=2), flush=True)
    print('DONE', out, flush=True)


if __name__ == '__main__':
    main()
