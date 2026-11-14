#!/usr/bin/env python3
"""RESEARCH_0005 ASC bounded GPU pilot: one seed0/fold0 arm.

ASC (Adjacent-Sentence Contrastive) changes the *unlabeled information source*:
it uses document order to form positive pairs of adjacent unlabeled sentences,
then runs InfoNCE on the encoder.  The downstream regression readout is the same
matched 96-step pure-supervision branch used by C0.

Arms:
  ctrl : no second-stage contrastive (lambda_u = 0), then 96 supervised steps
  adj  : adjacent-sentence positive pairs, then the same 96 supervised steps
  rand : random cross-document positive pairs (negative control), then the
         same 96 supervised steps

No DEV/TEST access.  Holdout labels are used only to write OOF predictions and
compute metrics after training.  Holdout text is not in the contrastive corpus.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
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
WORK = ROOT / 'Semi-Supervised-Regression-asc'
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
PREREG = WORK / 'docs/M1_ASC_PREREG_20261105.md'


def parse_id(i: str):
    m = re.match(r'^(.*)_(\d+)_(\d+)$', str(i))
    return (m.group(1), int(m.group(2)), int(m.group(3))) if m else None


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


class TextData(Dataset):
    def __init__(self, ids, texts, y):
        self.ids = list(ids)
        self.texts = list(texts)
        self.y = np.asarray(y, np.float32)

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        return self.texts[i], self.y[i], self.ids[i]


class PairData(Dataset):
    def __init__(self, pairs):
        self.pairs = list(pairs)

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, i):
        return self.pairs[i]


def collate_text(tok, max_len=128):
    def f(batch):
        texts = [x[0] for x in batch]
        y = torch.tensor(np.stack([x[1] for x in batch]), dtype=torch.float32)
        ids = [x[2] for x in batch]
        enc = tok(texts, padding=True, truncation=True, max_length=max_len,
                  return_tensors='pt')
        return enc, y, ids
    return f


def collate_pair(tok, max_len=128):
    def f(batch):
        a = [x[0] for x in batch]
        b = [x[1] for x in batch]
        ea = tok(a, padding=True, truncation=True, max_length=max_len,
                 return_tensors='pt')
        eb = tok(b, padding=True, truncation=True, max_length=max_len,
                 return_tensors='pt')
        return ea, eb
    return f


def build_corpus(data_root: Path):
    """Intersection of the three seed unlabeled pools, with document spans."""
    sets, texts = [], {}
    for s in (0, 1, 2):
        u = pd.read_parquet(data_root / f'lb500_s{s}' / 'train_ulb.parquet')
        sets.append(set(u['id']))
        for i, t in zip(u['id'], u['text']):
            texts.setdefault(i, t)
    corpus_ids = sorted(set.intersection(*sets))
    rows = []
    for i in corpus_ids:
        p = parse_id(i)
        if p:
            rows.append({'id': i, 'doc': p[0], 'start': p[1], 'end': p[2]})
    cdf = pd.DataFrame(rows).sort_values(['doc', 'start']).reset_index(drop=True)
    corpus_sha = hashlib.sha256('\n'.join(corpus_ids).encode()).hexdigest()
    return cdf, texts, corpus_sha


def build_adj_pairs(cdf: pd.DataFrame):
    pairs = []
    for _, g in cdf.groupby('doc'):
        g = g.sort_values('start').reset_index(drop=True)
        for k in range(len(g) - 1):
            pairs.append((str(g.iloc[k]['id']), str(g.iloc[k + 1]['id'])))
    return pairs


def build_random_pairs(cdf: pd.DataFrame, n: int, seed: int):
    ids = cdf['id'].astype(str).tolist()
    docs = cdf['doc'].astype(str).tolist()
    rng = np.random.default_rng(seed)
    pairs, seen = [], set()
    tries = 0
    max_tries = 50 * n + 10000
    while len(pairs) < n and tries < max_tries:
        tries += 1
        i, j = rng.integers(0, len(ids), 2)
        if i == j or docs[i] == docs[j]:
            continue
        key = (ids[i], ids[j])
        if key in seen:
            continue
        seen.add(key)
        pairs.append(key)
    if len(pairs) != n:
        raise RuntimeError(f'could only build {len(pairs)}/{n} random cross-doc pairs')
    return pairs


def mean_pool(encoder, batch):
    out = encoder(**batch, return_dict=True).last_hidden_state
    m = batch['attention_mask'].unsqueeze(-1).to(dtype=out.dtype)
    pooled = (out * m).sum(dim=1) / m.sum(dim=1).clamp_min(1)
    return F.normalize(pooled, dim=-1)


def run_contrastive(model, tok, pairs, text_by_id, args, dev, fold):
    ds = PairData([(text_by_id[a], text_by_id[b]) for a, b in pairs])
    dl = DataLoader(ds, batch_size=args.contrastive_batch_size, shuffle=True,
                    collate_fn=collate_pair(tok, args.max_length),
                    generator=torch.Generator().manual_seed(31_000 + fold))
    opt = torch.optim.AdamW(model.encoder.parameters(), lr=args.contrastive_lr,
                            weight_decay=args.contrastive_wd)
    it = iter(dl)
    losses = []
    model.train()
    for step in range(args.contrastive_steps):
        try:
            ea, eb = next(it)
        except StopIteration:
            it = iter(DataLoader(ds, batch_size=args.contrastive_batch_size,
                                 shuffle=True,
                                 collate_fn=collate_pair(tok, args.max_length),
                                 generator=torch.Generator().manual_seed(
                                     31_000 + fold + step + 1)))
            ea, eb = next(it)
        ea = {k: v.to(dev) for k, v in ea.items()}
        eb = {k: v.to(dev) for k, v in eb.items()}
        za = mean_pool(model.encoder, ea)
        zb = mean_pool(model.encoder, eb)
        logits = za @ zb.T / args.temperature
        labels = torch.arange(logits.size(0), device=dev)
        loss = 0.5 * (F.cross_entropy(logits, labels) +
                      F.cross_entropy(logits.T, labels))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if args.clip_grad_norm > 0:
            torch.nn.utils.clip_grad_norm_(model.encoder.parameters(),
                                           args.clip_grad_norm)
        opt.step()
        losses.append(float(loss.detach()))
        if (step + 1) % 10 == 0 or step == 0:
            print(f'[contrastive] step {step + 1}/{args.contrastive_steps} '
                  f'loss={losses[-1]:.6f}', flush=True)
    return losses


def run_supervised(model, tok, lb_train, y_train, args, dev, fold):
    ds = TextData(lb_train['id'].tolist(), lb_train['text'].tolist(), y_train)
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=True,
                    collate_fn=collate_text(tok, args.max_length),
                    generator=torch.Generator().manual_seed(17_000 + fold))
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr,
                            weight_decay=args.weight_decay)
    it = iter(dl)
    losses = []
    for step in range(args.steps):
        try:
            b, y, _ = next(it)
        except StopIteration:
            it = iter(DataLoader(ds, batch_size=args.batch_size, shuffle=True,
                                 collate_fn=collate_text(tok, args.max_length),
                                 generator=torch.Generator().manual_seed(
                                     17_000 + fold + step + 1)))
            b, y, _ = next(it)
        b = {k: v.to(dev) for k, v in b.items()}
        y = y.to(dev)
        model.train()
        pred = model(**b)
        loss = F.l1_loss(pred, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if args.clip_grad_norm > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(),
                                           args.clip_grad_norm)
        opt.step()
        losses.append(float(loss.detach()))
        if (step + 1) % 16 == 0 or step == 0:
            print(f'[sup] step {step + 1}/{args.steps} loss={losses[-1]:.6f}',
                  flush=True)
    return losses


def metrics(y, p):
    m = metric_report(y, p)
    return {
        'macro_mae': float(m['macro_mae_original_scale']),
        'macro_pearson': float(np.mean([m[d]['pearson'] for d in DIMS])),
        'macro_ccc': float(np.mean([m[d]['ccc'] for d in DIMS])),
        'macro_r2': float(np.mean([m[d]['r2'] for d in DIMS])),
        'per_dim': {d: {k: float(m[d][k]) for k in ('mae', 'pearson', 'ccc', 'r2')}
                    for d in DIMS},
        'pred_std': {d: float(p[:, i].std()) for i, d in enumerate(DIMS)},
        'true_std': {d: float(y[:, i].std()) for i, d in enumerate(DIMS)},
        'mean_bias': {d: float((p[:, i] - y[:, i]).mean()) for i, d in enumerate(DIMS)},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--fold', type=int, default=0)
    ap.add_argument('--manifest', type=Path,
                    default=REPO / 'outputs/p0/fold_manifest.json')
    ap.add_argument('--data-seed', type=int, default=0, choices=(0, 1, 2))
    ap.add_argument('--data-root', type=Path,
                    default=ROOT / 'data/emobank_processed')
    ap.add_argument('--pretrain-path', type=Path,
                    default=ROOT / 'pretrained/roberta-base-simcse')
    ap.add_argument('--base-ckpt', type=Path,
                    default=REPO / 'outputs/simcse_e0/seed0_fold0/base.pth')
    ap.add_argument('--out-dir', type=Path, required=True)
    ap.add_argument('--arm', choices=('ctrl', 'adj', 'rand'), required=True)
    ap.add_argument('--steps', type=int, default=96)
    ap.add_argument('--batch-size', type=int, default=16)
    ap.add_argument('--lr', type=float, default=5e-6)
    ap.add_argument('--weight-decay', type=float, default=0.01)
    ap.add_argument('--clip-grad-norm', type=float, default=1.0)
    ap.add_argument('--max-length', type=int, default=128)
    ap.add_argument('--contrastive-steps', type=int, default=0)
    ap.add_argument('--contrastive-epochs', type=float, default=1.0)
    ap.add_argument('--contrastive-batch-size', type=int, default=64)
    ap.add_argument('--contrastive-lr', type=float, default=1e-5)
    ap.add_argument('--contrastive-wd', type=float, default=0.01)
    ap.add_argument('--temperature', type=float, default=0.05)
    ap.add_argument('--pair-seed', type=int, default=20261105)
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--device', default='cuda')
    a = ap.parse_args()

    if a.smoke:
        a.steps = 2
        if a.arm != 'ctrl':
            a.contrastive_steps = 2
    if a.arm == 'ctrl' and a.contrastive_steps != 0:
        raise ValueError('ctrl arm must have zero contrastive steps')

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
    man = json.loads(a.manifest.read_text())
    hold_ids = [str(i) for i in man['fold_ids'][str(a.fold)]]
    hold_set = set(hold_ids)
    train_ids = [str(i) for i in lb['id'] if str(i) not in hold_set]
    if len(hold_ids) != 100 or len(train_ids) != 400:
        raise ValueError('bad fold sizes')
    if set(train_ids) & hold_set:
        raise ValueError('held-out ids leaked into training ids')
    lb_train = lb[lb['id'].astype(str).isin(train_ids)].reset_index(drop=True)
    lb_hold = lb[lb['id'].astype(str).isin(hold_ids)].reset_index(drop=True)
    if len(lb_train) != 400 or len(lb_hold) != 100:
        raise ValueError('label frames do not match fold')
    y_train = lb_train.loc[:, list(NORM_COLUMNS)].to_numpy(np.float32)
    y_hold = lb_hold.loc[:, list(NORM_COLUMNS)].to_numpy(np.float32)

    # Unlabeled corpus is the three-seed intersection; assert no holdout text.
    cdf, text_by_id, corpus_sha = build_corpus(a.data_root)
    corpus_ids = cdf['id'].astype(str).tolist()
    overlap = set(corpus_ids) & hold_set
    if overlap:
        raise RuntimeError(f'holdout ids in contrastive corpus: {len(overlap)}')
    for i in train_ids + hold_ids:
        if i not in text_by_id and i not in set(lb['id'].astype(str)):
            raise RuntimeError(f'missing text for {i}')

    adj_pairs = build_adj_pairs(cdf)
    if a.arm == 'adj':
        pairs = adj_pairs
    elif a.arm == 'rand':
        pairs = build_random_pairs(cdf, len(adj_pairs), a.pair_seed)
    else:
        pairs = []
    if a.arm != 'ctrl' and a.contrastive_steps <= 0:
        a.contrastive_steps = int(math.ceil(
            len(pairs) * a.contrastive_epochs / a.contrastive_batch_size))
    if a.arm != 'ctrl' and a.contrastive_steps <= 0:
        raise ValueError('non-ctrl arm needs a positive contrastive budget')
    pair_sha = hashlib.sha256(
        '\n'.join(f'{x}\t{y}' for x, y in pairs).encode()).hexdigest()

    tok = AutoTokenizer.from_pretrained(str(a.pretrain_path),
                                        local_files_only=True, use_fast=True)
    model = RobertaVADRegressor(str(a.pretrain_path), dropout=0.1,
                                offline=True).to(dev)
    ck = torch.load(a.base_ckpt, map_location='cpu', weights_only=False)
    model.load_state_dict(ck['model'], strict=True)
    print(f'[base] loaded {a.base_ckpt} steps={ck.get("steps")} '
          f'lr={ck.get("lr")}', flush=True)

    contrastive_losses = []
    if a.arm != 'ctrl':
        print(f'[contrastive] arm={a.arm} pairs={len(pairs)} '
              f'steps={a.contrastive_steps}', flush=True)
        contrastive_losses = run_contrastive(
            model, tok, pairs, text_by_id, a, dev, a.fold)
        torch.save({'encoder': model.encoder.state_dict(),
                    'arm': a.arm,
                    'contrastive_steps': a.contrastive_steps,
                    'pair_sha256': pair_sha,
                    'losses': contrastive_losses},
                   out / 'encoder_after_contrastive.pth')

    # Fixed seed for the supervised branch: identical dropout masks/data order
    # for all three arms.
    set_seed(2_000 + a.fold)
    sup_losses = run_supervised(model, tok, lb_train, y_train, a, dev, a.fold)

    model.eval()
    hs = TextData(lb_hold['id'].tolist(), lb_hold['text'].tolist(), y_hold)
    hdl = DataLoader(hs, batch_size=32, shuffle=False,
                     collate_fn=collate_text(tok, a.max_length))
    raw_h, ids_h = [], []
    with torch.inference_mode():
        for b, y, bid in hdl:
            b = {k: v.to(dev) for k, v in b.items()}
            raw_h.append(model(**b).float().cpu())
            ids_h.extend(bid)
    raw_h = torch.cat(raw_h).numpy()

    # Existing VRR post-processing, identical for every arm, target-only text.
    l_feat = encode(model.encoder, lb_train['text'].tolist(), tok, dev).to(dev)
    hold_feat = encode(model.encoder, lb_hold['text'].tolist(), tok, dev).to(dev)
    ulb = pd.read_parquet(split_dir / 'train_ulb.parquet')
    raw_ulb = predict_texts(model, ulb['text'].tolist(), tok, dev, bs=64)
    mu_ulb = raw_ulb.mean(0).to(dev)
    q = knn_calibrate(torch.tensor(raw_h, device=dev), hold_feat, l_feat,
                      torch.tensor(y_train, device=dev), 20, 0.1, 0.4, 0.3)
    q = mu_ulb + (q - mu_ulb) * 1.2
    vrr_h = q.cpu().numpy()

    df = pd.DataFrame({'id': ids_h, 'fold': a.fold})
    for j, d in enumerate(DIMS):
        df[f'y_{d}'] = y_hold[:, j]
        df[f'raw_{d}'] = raw_h[:, j]
        df[f'vrr_{d}'] = vrr_h[:, j]
    df.to_parquet(out / 'oof_predictions.parquet', index=False)

    res = {
        'candidate': 'ASC (Adjacent-Sentence Contrastive)',
        'arm': a.arm,
        'fold': a.fold,
        'data_seed': a.data_seed,
        'n': int(len(df)),
        'n_train': int(len(lb_train)),
        'n_holdout': int(len(lb_hold)),
        'raw': metrics(y_hold, raw_h),
        'vrr': metrics(y_hold, vrr_h),
        'contrastive_loss_first': (contrastive_losses[0]
                                   if contrastive_losses else None),
        'contrastive_loss_last': (contrastive_losses[-1]
                                  if contrastive_losses else None),
        'sup_loss_first': sup_losses[0] if sup_losses else None,
        'sup_loss_last': sup_losses[-1] if sup_losses else None,
        'n_adj_pairs': len(adj_pairs),
        'n_pairs_used': len(pairs),
        'pair_sha256': pair_sha,
        'corpus_n': len(corpus_ids),
        'corpus_sha256': corpus_sha,
        'contrastive_corpus': 'intersection of lb500_s0/s1/s2 train_ulb',
        'base_ckpt': str(a.base_ckpt),
        'base_ckpt_sha256': sha256_file(a.base_ckpt),
        'script_sha256': sha256_file(Path(__file__)),
        'prereg_sha256': sha256_file(PREREG),
        'holdout_in_contrastive_corpus': False,
        'holdout_labels_used_in_training': False,
        'dev_read': False,
        'test_read': False,
        'smoke': bool(a.smoke),
    }
    (out / 'asc_metrics.json').write_text(json.dumps(res, indent=2) + '\n')
    (out / 'run_config.json').write_text(json.dumps({
        **vars(a), 'device': str(dev),
        'fold': a.fold,
        'train_ids_sha256': hashlib.sha256('\n'.join(train_ids).encode()).hexdigest(),
        'holdout_ids_sha256': hashlib.sha256('\n'.join(hold_ids).encode()).hexdigest(),
        'contrastive_losses': contrastive_losses,
        'sup_losses': sup_losses,
    }, indent=2, default=str) + '\n')
    (out / 'label_isolation.json').write_text(json.dumps({
        'fold': a.fold, 'train_n': len(lb_train), 'holdout_n': len(lb_hold),
        'train_holdout_overlap': len(set(train_ids) & hold_set),
        'holdout_labels_used_in_training': False,
        'holdout_in_contrastive_corpus': False,
        'raw_csv_read': False, 'dev_read': False, 'test_read': False,
    }, indent=2) + '\n')
    torch.save({'model': model.state_dict(), 'arm': a.arm,
                'steps': a.steps, 'smoke': bool(a.smoke)},
               out / 'base_after_sup.pth')
    print(json.dumps({'arm': a.arm, 'raw': res['raw'], 'vrr': res['vrr']},
                     indent=2), flush=True)
    print('DONE', out, flush=True)


if __name__ == '__main__':
    main()
