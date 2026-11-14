#!/usr/bin/env python3
"""RESEARCH_0010 ZSPA bounded seed0/fold0 GPU pilot, one arm.

Model = frozen-init UVR-SimCSE base + main 2-layer head + a small zero-initialized
side branch Linear(21, 3) fed by label-free zero-shot profile features.

  ctrl : side vector = 0 (branch stays exactly zero), lambda_u = 0
  zspa : real side vector
  shuf : side rows permuted within train / within holdout (negative control)

All arms share the same 96 steps, data order, dropout seed, optimizer and eval.
No DEV/TEST.  Holdout labels are used only to write the OOF row and metrics.
No checkpoint is saved.  Refuses to overwrite a nonempty output directory.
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
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer

ROOT = Path('/root/autodl-tmp/rankup_project')
REPO = ROOT / 'Semi-Supervised-Regression-comp2'
WORK = ROOT / 'Semi-Supervised-Regression-zspa'
PREREG = WORK / 'docs/M1_ZSPA_PREREG_20261105.md'
SIDE = WORK / 'outputs/zspa/side_features.parquet'
DIMS = ('V', 'A', 'D')
SIDE_LR = 1e-3


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


class TextData(Dataset):
    def __init__(self, ids, texts, y, side):
        self.ids, self.texts = list(ids), list(texts)
        self.y = np.asarray(y, np.float32)
        self.side = np.asarray(side, np.float32)

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        return self.texts[i], self.y[i], self.ids[i], self.side[i]


def collate(tok, max_len=128):
    def f(batch):
        texts = [x[0] for x in batch]
        y = torch.tensor(np.stack([x[1] for x in batch]), dtype=torch.float32)
        ids = [x[2] for x in batch]
        side = torch.tensor(np.stack([x[3] for x in batch]), dtype=torch.float32)
        enc = tok(texts, padding=True, truncation=True, max_length=max_len,
                  return_tensors='pt')
        return enc, y, ids, side
    return f


class ZSPAModel(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base
        self.side = nn.Linear(21, 3, bias=False)
        nn.init.zeros_(self.side.weight)

    @property
    def encoder(self):
        return self.base.encoder

    def forward(self, side=None, **inputs):
        out = self.base(**inputs)
        if side is not None:
            out = out + self.side(side)
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--fold', type=int, default=0)
    ap.add_argument('--manifest', type=Path, default=REPO / 'outputs/p0/fold_manifest.json')
    ap.add_argument('--data-seed', type=int, default=0)
    ap.add_argument('--data-root', type=Path, default=ROOT / 'data/emobank_processed')
    ap.add_argument('--pretrain-path', type=Path, default=ROOT / 'pretrained/roberta-base-simcse')
    ap.add_argument('--base-ckpt', type=Path, default=REPO / 'outputs/simcse_e0/seed0_fold0/base.pth')
    ap.add_argument('--side-features', type=Path, default=SIDE)
    ap.add_argument('--out-dir', type=Path, required=True)
    ap.add_argument('--arm', choices=('ctrl', 'zspa', 'shuf'), required=True)
    ap.add_argument('--steps', type=int, default=96)
    ap.add_argument('--batch-size', type=int, default=16)
    ap.add_argument('--lr', type=float, default=5e-6)
    ap.add_argument('--side-lr', type=float, default=SIDE_LR)
    ap.add_argument('--weight-decay', type=float, default=0.01)
    ap.add_argument('--clip-grad-norm', type=float, default=1.0)
    ap.add_argument('--max-length', type=int, default=128)
    ap.add_argument('--shuffle-seed', type=int, default=20261105)
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--device', default='cuda')
    a = ap.parse_args()
    if a.smoke:
        a.steps = 2
    if a.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but not available')
    dev = torch.device(a.device if torch.cuda.is_available() else 'cpu')
    out = a.out_dir.resolve()
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f'Refusing to overwrite nonempty output: {out}')
    out.mkdir(parents=True, exist_ok=True)

    sys.path.insert(0, str(REPO))
    from semilearn.datasets.nlp_datasets.emobank import NORM_COLUMNS, read_gold  # noqa
    from scripts.vad_research.train_roberta_vad_supervised import (  # noqa
        RobertaVADRegressor, set_seed)
    from scripts.vad_research.train_acvr import (  # noqa
        encode, knn_calibrate, predict_texts)
    from scripts.emobank.train_emobank_supervised import metric_report  # noqa

    # --- fold data ---
    split_dir = a.data_root / f'lb500_s{a.data_seed}'
    lb = read_gold(split_dir / 'train_lb.parquet', expected_n=500)
    lb['id'] = lb['id'].astype(str)
    man = json.loads(a.manifest.read_text())
    hold_ids = [str(i) for i in man['fold_ids'][str(a.fold)]]
    hold_set = set(hold_ids)
    train_ids = [str(i) for i in lb['id'] if str(i) not in hold_set]
    if len(hold_ids) != 100 or len(train_ids) != 400:
        raise ValueError('bad fold sizes')
    if set(train_ids) & hold_set:
        raise ValueError('held-out ids leaked into training ids')
    lb_train = lb[lb['id'].isin(train_ids)].reset_index(drop=True)
    lb_hold = lb[lb['id'].isin(hold_ids)].reset_index(drop=True)
    y_train = lb_train.loc[:, list(NORM_COLUMNS)].to_numpy(np.float32)
    y_hold = lb_hold.loc[:, list(NORM_COLUMNS)].to_numpy(np.float32)

    sdf = pd.read_parquet(a.side_features)
    scols = [c for c in sdf.columns if c not in ('id', 'split')]
    if len(scols) != 21:
        raise RuntimeError(f'expected 21 side columns, got {len(scols)}')
    idx = sdf.set_index('id')
    s_tr = idx.loc[train_ids, scols].to_numpy(np.float64)
    s_ho = idx.loc[hold_ids, scols].to_numpy(np.float64)
    if not (np.isfinite(s_tr).all() and np.isfinite(s_ho).all()):
        raise RuntimeError('non-finite side features')

    rng = np.random.default_rng(a.shuffle_seed)
    if a.arm == 'ctrl':
        side_tr = np.zeros_like(s_tr)
        side_ho = np.zeros_like(s_ho)
    elif a.arm == 'zspa':
        side_tr, side_ho = s_tr, s_ho
    else:
        side_tr = s_tr[rng.permutation(len(s_tr))]
        side_ho = s_ho[rng.permutation(len(s_ho))]

    print(f'[data] train={len(lb_train)} hold={len(lb_hold)} arm={a.arm} '
          f'side_std_mean={float(s_tr.std(0).mean()):.4f}', flush=True)

    # --- model ---
    tok = AutoTokenizer.from_pretrained(str(a.pretrain_path),
                                        local_files_only=True, use_fast=True)
    base = RobertaVADRegressor(str(a.pretrain_path), dropout=0.1, offline=True).to(dev)
    ck = torch.load(a.base_ckpt, map_location='cpu', weights_only=False)
    base.load_state_dict(ck['model'], strict=True)
    model = ZSPAModel(base).to(dev)
    w0 = float(model.side.weight.detach().norm())
    print(f'[base] loaded {a.base_ckpt} steps={ck.get("steps")} side_w0={w0:.6f}', flush=True)

    side_params = list(model.side.parameters())
    main_params = [p for n, p in model.named_parameters() if not n.startswith('side.')]
    opt = torch.optim.AdamW([
        {'params': main_params, 'lr': a.lr, 'weight_decay': a.weight_decay},
        {'params': side_params, 'lr': a.side_lr, 'weight_decay': a.weight_decay},
    ])

    ds = TextData(lb_train['id'].tolist(), lb_train['text'].astype(str).tolist(),
                  y_train, side_tr)
    dl = DataLoader(ds, batch_size=a.batch_size, shuffle=True, collate_fn=collate(tok, a.max_length),
                    generator=torch.Generator().manual_seed(17_000 + a.fold))
    it = iter(dl)
    set_seed(2_000 + a.fold)
    logs = []
    for step in range(a.steps):
        try:
            b, y, _, sb = next(it)
        except StopIteration:
            it = iter(dl)
            b, y, _, sb = next(it)
        b = {k: v.to(dev) for k, v in b.items()}
        y, sb = y.to(dev), sb.to(dev)
        model.train()
        pred = model(side=sb, **b)
        sup = F.l1_loss(pred, y)
        opt.zero_grad(set_to_none=True)
        sup.backward()
        if a.clip_grad_norm > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), a.clip_grad_norm)
        opt.step()
        rec = {'step': step + 1, 'sup_l1': float(sup.detach()),
               'side_w_norm': float(model.side.weight.detach().norm())}
        logs.append(rec)
        if (step + 1) % 16 == 0 or step == 0:
            print(f"[sup] {step + 1}/{a.steps} L1={rec['sup_l1']:.6f} "
                  f"side_w={rec['side_w_norm']:.6f}", flush=True)

    # --- evaluation: Student Raw + existing VRR post-processing ---
    model.eval()
    hs = TextData(lb_hold['id'].tolist(), lb_hold['text'].astype(str).tolist(),
                  y_hold, side_ho)
    hdl = DataLoader(hs, batch_size=32, shuffle=False,
                     collate_fn=collate(tok, a.max_length))
    raw_h, ids_h = [], []
    with torch.inference_mode():
        for b, y, bid, sb in hdl:
            b = {k: v.to(dev) for k, v in b.items()}
            raw_h.append(model(side=sb.to(dev), **b).float().cpu())
            ids_h.extend(bid)
    raw_h = torch.cat(raw_h).numpy()

    l_feat = encode(model.encoder, lb_train['text'].astype(str).tolist(), tok, dev).to(dev)
    hold_feat = encode(model.encoder, lb_hold['text'].astype(str).tolist(), tok, dev).to(dev)
    ulb = pd.read_parquet(split_dir / 'train_ulb.parquet')
    if set(ulb['id'].astype(str)) & hold_set:
        raise RuntimeError('holdout id in unlabeled pool')
    # ulb centering statistic uses the main branch (side=None -> zero side);
    # it is a per-dimension constant, not a per-sample correction.
    raw_ulb = predict_texts(model, ulb['text'].astype(str).tolist(), tok, dev, bs=64)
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
            'sd_ratio': {d: float(p[:, i].std() / max(y[:, i].std(), 1e-12))
                         for i, d in enumerate(DIMS)},
            'mean_bias': {d: float((p[:, i] - y[:, i]).mean()) for i, d in enumerate(DIMS)},
            'out_of_range_count': int(m['out_of_range_count']),
        }

    side_w_final = model.side.weight.detach().cpu().numpy()
    res = {
        'candidate': 'ZSPA (Zero-Shot Profile Augmentation)',
        'arm': a.arm, 'fold': a.fold, 'data_seed': a.data_seed,
        'n': int(len(df)), 'n_train': 400, 'n_holdout': 100,
        'raw': metrics(y_hold, raw_h), 'vrr': metrics(y_hold, vrr_h),
        'side_lr': a.side_lr, 'main_lr': a.lr,
        'side_w_norm_start': w0,
        'side_w_norm_end': float(np.linalg.norm(side_w_final)),
        'side_w_final': side_w_final.tolist(),
        'sup_loss_first': logs[0]['sup_l1'] if logs else None,
        'sup_loss_last': logs[-1]['sup_l1'] if logs else None,
        'shuffle_seed': a.shuffle_seed if a.arm == 'shuf' else None,
        'side_features': str(a.side_features),
        'side_features_sha256': sha256_file(a.side_features),
        'base_ckpt': str(a.base_ckpt), 'base_ckpt_sha256': sha256_file(a.base_ckpt),
        'prereg_sha256': sha256_file(PREREG),
        'script_sha256': sha256_file(Path(__file__)),
        'train_ids_sha256': hashlib.sha256('\n'.join(train_ids).encode()).hexdigest(),
        'holdout_ids_sha256': hashlib.sha256('\n'.join(hold_ids).encode()).hexdigest(),
        'holdout_labels_used_in_training': False,
        'holdout_in_unlabeled_corpus': False,
        'dev_read': False, 'test_read': False,
        'checkpoint_saved': False, 'smoke': bool(a.smoke),
    }
    (out / 'zspa_metrics.json').write_text(json.dumps(res, indent=2) + '\n')
    (out / 'run_config.json').write_text(json.dumps({
        **vars(a), 'device': str(dev), 'logs': logs}, indent=2, default=str) + '\n')
    (out / 'label_isolation.json').write_text(json.dumps({
        'fold': a.fold, 'train_n': 400, 'holdout_n': 100,
        'train_holdout_overlap': len(set(train_ids) & hold_set),
        'holdout_labels_used_in_training': False,
        'holdout_text_used_for_label_free_side_features': True,
        'holdout_in_unlabeled_corpus': False,
        'raw_csv_read': False, 'dev_read': False, 'test_read': False,
    }, indent=2) + '\n')
    print(json.dumps({'arm': a.arm, 'raw': res['raw'], 'vrr': res['vrr'],
                      'side_w_norm_end': res['side_w_norm_end']}, indent=2))
    print('DONE', out)


if __name__ == '__main__':
    main()
