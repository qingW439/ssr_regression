#!/usr/bin/env python3
"""RESEARCH_0006 RMSC bounded seed0/fold0 pilot: one arm.

ctrl : matched pure-supervision control (lambda_u = 0)
msc  : L1 + lambda_msc * MSE(f(sub_mlm), sg(f(orig))) on unlabeled pairs
rnd  : negative control, same positions/count but random-vocabulary tokens,
       lambda_rnd calibrated to the same 10% gradient budget

No DEV/TEST access.  Holdout labels are used only for OOF metrics after training.
"""
from __future__ import annotations

import argparse
import hashlib
import json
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
WORK = ROOT / 'Semi-Supervised-Regression-msc'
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
PREREG = WORK / 'docs/M1_RMSC_PREREG_20261105.md'


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def build_corpus(data_root: Path):
    sets, texts = [], {}
    for s in (0, 1, 2):
        u = pd.read_parquet(data_root / f'lb500_s{s}' / 'train_ulb.parquet')
        sets.append(set(u['id'].astype(str)))
        for i, t in zip(u['id'], u['text']):
            texts.setdefault(str(i), t)
    ids = sorted(set.intersection(*sets))
    return ids, [texts[i] for i in ids]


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


def metrics(y, p):
    m = metric_report(y, p)
    return {
        'macro_mae': float(m['macro_mae_original_scale']),
        'macro_pearson': float(np.mean([m[d]['pearson'] for d in DIMS])),
        'macro_ccc': float(np.mean([m[d]['ccc'] for d in DIMS])),
        'macro_r2': float(np.mean([m[d]['r2'] for d in DIMS])),
        'per_dim': {d: {k: float(m[d][k]) for k in
                        ('mae', 'pearson', 'srcc', 'ccc', 'r2')}
                    for d in DIMS},
        'pred_std': {d: float(p[:, i].std()) for i, d in enumerate(DIMS)},
        'true_std': {d: float(y[:, i].std()) for i, d in enumerate(DIMS)},
        'mean_bias': {d: float((p[:, i] - y[:, i]).mean())
                      for i, d in enumerate(DIMS)},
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
    ap.add_argument('--subs', type=Path,
                    default=WORK / 'outputs/msc/substitutions.jsonl')
    ap.add_argument('--out-dir', type=Path, required=True)
    ap.add_argument('--arm', choices=('ctrl', 'msc', 'rnd'), required=True)
    ap.add_argument('--lam', type=float, default=0.0)
    ap.add_argument('--steps', type=int, default=96)
    ap.add_argument('--batch-size', type=int, default=16)
    ap.add_argument('--lr', type=float, default=5e-6)
    ap.add_argument('--weight-decay', type=float, default=0.01)
    ap.add_argument('--clip-grad-norm', type=float, default=1.0)
    ap.add_argument('--max-length', type=int, default=128)
    ap.add_argument('--eval-batch-size', type=int, default=32)
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--device', default='cuda')
    a = ap.parse_args()

    if a.arm == 'ctrl' and a.lam != 0.0:
        raise ValueError('ctrl arm must have lam=0')
    if a.arm != 'ctrl' and a.lam <= 0:
        raise ValueError('non-ctrl arm needs a positive lam')
    if a.smoke:
        a.steps = 2

    dev = torch.device(a.device if torch.cuda.is_available() else 'cpu')
    if a.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but not available')
    out = a.out_dir.resolve()
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f'Refusing to overwrite nonempty output: {out}')
    out.mkdir(parents=True, exist_ok=True)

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
    y_train = lb_train.loc[:, list(NORM_COLUMNS)].to_numpy(np.float32)
    y_hold = lb_hold.loc[:, list(NORM_COLUMNS)].to_numpy(np.float32)

    corpus_ids, corpus_texts = build_corpus(a.data_root)
    text_by_id = dict(zip(corpus_ids, corpus_texts))
    if set(corpus_ids) & hold_set:
        raise RuntimeError('holdout text in unlabeled corpus')

    rows = [json.loads(x) for x in a.subs.read_text(encoding='utf-8').splitlines()
            if x.strip()]
    pairs = []
    edit_counts = {}
    for r in rows:
        i = str(r['id'])
        if i not in text_by_id or i in hold_set:
            continue
        sub = r['sub_mlm'] if a.arm != 'rnd' else r['sub_rnd']
        if not sub or not str(sub).strip():
            continue
        pairs.append((text_by_id[i], str(sub)))
        edit_counts[i] = int(r.get('n_edit', 0))
    if len(pairs) < 1000:
        raise RuntimeError(f'too few usable substitution pairs: {len(pairs)}')
    print(f'[pairs] arm={a.arm} n={len(pairs)}', flush=True)

    tok = AutoTokenizer.from_pretrained(str(a.pretrain_path),
                                        local_files_only=True, use_fast=True)
    model = RobertaVADRegressor(str(a.pretrain_path), dropout=0.1,
                                offline=True).to(dev)
    ck = torch.load(a.base_ckpt, map_location='cpu', weights_only=False)
    model.load_state_dict(ck['model'], strict=True)
    print(f'[base] loaded {a.base_ckpt} steps={ck.get("steps")} '
          f'lr={ck.get("lr")}', flush=True)

    ds_l = TextData(lb_train['id'].tolist(), lb_train['text'].tolist(), y_train)
    dl_l = DataLoader(ds_l, batch_size=a.batch_size, shuffle=True,
                      collate_fn=collate_text(tok, a.max_length),
                      generator=torch.Generator().manual_seed(17_000 + a.fold))
    it_l = iter(dl_l)
    ds_u = PairData(pairs)
    dl_u = DataLoader(ds_u, batch_size=a.batch_size, shuffle=True,
                      collate_fn=collate_pair(tok, a.max_length),
                      generator=torch.Generator().manual_seed(31_000 + a.fold))
    it_u = iter(dl_u)

    opt = torch.optim.AdamW(model.parameters(), lr=a.lr,
                            weight_decay=a.weight_decay)
    set_seed(2_000 + a.fold)
    sup_losses, aux_losses, grad_norms = [], [], []
    for step in range(a.steps):
        try:
            b, y, _ = next(it_l)
        except StopIteration:
            it_l = iter(DataLoader(ds_l, batch_size=a.batch_size, shuffle=True,
                                   collate_fn=collate_text(tok, a.max_length),
                                   generator=torch.Generator().manual_seed(
                                       17_000 + a.fold + step + 1)))
            b, y, _ = next(it_l)
        b = {k: v.to(dev) for k, v in b.items()}
        y = y.to(dev)
        model.train()
        # identical labeled-forward dropout masks across all three arms
        torch.manual_seed(90_000 + a.fold * 1000 + step)
        pred = model(**b)
        loss = F.l1_loss(pred, y)
        aux_val = None
        if a.arm != 'ctrl':
            try:
                ea, eb = next(it_u)
            except StopIteration:
                it_u = iter(DataLoader(ds_u, batch_size=a.batch_size,
                                       shuffle=True,
                                       collate_fn=collate_pair(tok, a.max_length),
                                       generator=torch.Generator().manual_seed(
                                           31_000 + a.fold + step + 1)))
                ea, eb = next(it_u)
            ea = {k: v.to(dev) for k, v in ea.items()}
            eb = {k: v.to(dev) for k, v in eb.items()}
            with torch.no_grad():
                p_orig = model(**ea)
            p_sub = model(**eb)
            aux = F.mse_loss(p_sub, p_orig)
            loss = loss + a.lam * aux
            aux_val = float(aux.detach())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = float(torch.sqrt(sum(p.grad.detach().float().pow(2).sum()
                                  for p in model.parameters()
                                  if p.grad is not None)))
        if a.clip_grad_norm > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), a.clip_grad_norm)
        opt.step()
        sup_losses.append(float(F.l1_loss(pred.detach(), y).cpu()))
        aux_losses.append(aux_val)
        grad_norms.append(gn)
        if (step + 1) % 16 == 0 or step == 0:
            print(f'[sup] step {step + 1}/{a.steps} '
                  f'l1={sup_losses[-1]:.6f} aux={aux_val} '
                  f'gnorm={gn:.4f}', flush=True)

    model.eval()
    hs = TextData(lb_hold['id'].tolist(), lb_hold['text'].tolist(), y_hold)
    hdl = DataLoader(hs, batch_size=a.eval_batch_size, shuffle=False,
                     collate_fn=collate_text(tok, a.max_length))
    raw_h, ids_h = [], []
    with torch.inference_mode():
        for b, y, bid in hdl:
            b = {k: v.to(dev) for k, v in b.items()}
            raw_h.append(model(**b).float().cpu())
            ids_h.extend(bid)
    raw_h = torch.cat(raw_h).numpy()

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
        'candidate': 'RMSC (Round-trip-verified MLM Substitution Consistency)',
        'task_id': 'RESEARCH_0006',
        'arm': a.arm,
        'fold': a.fold,
        'data_seed': a.data_seed,
        'n': int(len(df)),
        'n_train': int(len(lb_train)),
        'n_holdout': int(len(lb_hold)),
        'lambda': a.lam,
        'raw': metrics(y_hold, raw_h),
        'vrr': metrics(y_hold, vrr_h),
        'sup_loss_first': sup_losses[0],
        'sup_loss_last': sup_losses[-1],
        'aux_loss_first': aux_losses[0] if aux_losses else None,
        'aux_loss_last': aux_losses[-1] if aux_losses else None,
        'grad_norm_max': float(np.max(grad_norms)),
        'n_pairs': len(pairs),
        'base_ckpt': str(a.base_ckpt),
        'base_ckpt_sha256': sha256_file(a.base_ckpt),
        'subs_path': str(a.subs),
        'subs_sha256': sha256_file(a.subs),
        'script_sha256': sha256_file(Path(__file__)),
        'prereg_sha256': sha256_file(PREREG),
        'holdout_labels_used_in_training': False,
        'holdout_in_unlabeled_pairs': False,
        'dev_read': False,
        'test_read': False,
        'smoke': bool(a.smoke),
    }
    (out / 'msc_metrics.json').write_text(json.dumps(res, indent=2) + '\n')
    (out / 'run_config.json').write_text(json.dumps({
        **vars(a), 'device': str(dev), 'fold': a.fold,
        'train_ids_sha256': hashlib.sha256('\n'.join(train_ids).encode()).hexdigest(),
        'holdout_ids_sha256': hashlib.sha256('\n'.join(hold_ids).encode()).hexdigest(),
        'sup_losses': sup_losses, 'aux_losses': aux_losses,
        'grad_norms': grad_norms,
    }, indent=2, default=str) + '\n')
    (out / 'label_isolation.json').write_text(json.dumps({
        'fold': a.fold, 'train_n': len(lb_train), 'holdout_n': len(lb_hold),
        'train_holdout_overlap': len(set(train_ids) & hold_set),
        'holdout_labels_used_in_training': False,
        'holdout_in_unlabeled_pairs': False,
        'dev_read': False, 'test_read': False,
    }, indent=2) + '\n')
    torch.save({'head': model.head.state_dict(), 'arm': a.arm,
                'steps': a.steps, 'smoke': bool(a.smoke)},
               out / 'head.pth')
    print(json.dumps({'arm': a.arm, 'raw': res['raw'], 'vrr': res['vrr']},
                     indent=2), flush=True)
    print('DONE', out, flush=True)


if __name__ == '__main__':
    main()
