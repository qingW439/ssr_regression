#!/usr/bin/env python3
"""Histogram-distributional VAD regression (H-S supervised / H-U semi-supervised).

Replaces only the final regression head and its training target: the RoBERTa
encoder, pooling, pseudo-targets (target_raw), data protocol and readout budget
are unchanged. Decoding is expectation + construction-derived bias correction
(pre-registered); median decoding is logged as a diagnostic only.
"""
import argparse
import copy
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer

REPO = Path(__file__).resolve().parents[2]
ASSETS = Path(os.environ.get('SSR_ASSETS', '/root/autodl-tmp/rankup_project'))
ROOT = ASSETS
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / 'src/hdtm'))
from semilearn.datasets.nlp_datasets.emobank import GoldData, TextCollator, read_gold  # noqa: E402
from scripts.vad_research.train_roberta_vad_supervised import RobertaVADRegressor, set_seed  # noqa: E402
from hist_loss import K, HistHead, decode_corrected, decode_expectation, decode_median, hist_loss  # noqa: E402
from budget_protocol import BudgetProtocol, assert_v2_output
from initialization import resolve_init  # noqa: E402

DATA = ROOT / 'data/emobank_processed'
AV = ROOT / 'Semi-Supervised-Regression-avrrc/outputs'
A = ROOT / 'm1_v2_assets'
DIMS = ('V', 'A', 'D')


class UTexts(Dataset):
    def __init__(self, texts):
        self.texts = texts

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, i):
        return i, self.texts[i]


class HistVAD(nn.Module):
    def __init__(self, init_path, dropout=0.1):
        super().__init__()
        base = RobertaVADRegressor(str(init_path), dropout=dropout, offline=True)
        self.encoder = base.encoder
        self.dropout = base.dropout
        self.head = HistHead(self.encoder.config.hidden_size)

    def forward(self, **inputs):
        states = self.encoder(**inputs, return_dict=True).last_hidden_state
        m = inputs['attention_mask'].unsqueeze(-1).to(states.dtype)
        pooled = (states * m).sum(1) / m.sum(1).clamp_min(1)
        return self.head(self.dropout(pooled))       # (B,3,K)


def param_groups(model, base_lr, decay):
    n = len(model.encoder.encoder.layer)
    groups = [{'params': list(model.encoder.embeddings.parameters()), 'lr': base_lr * (decay ** n)}]
    for i, layer in enumerate(model.encoder.encoder.layer):
        groups.append({'params': list(layer.parameters()), 'lr': base_lr * (decay ** (n - 1 - i))})
    groups.append({'params': list(model.head.parameters()), 'lr': base_lr})
    return groups


def metrics(Y, P):
    from scipy.stats import spearmanr
    per = {}
    for i, d in enumerate(DIMS):
        y, x = Y[:, i], P[:, i]
        q = np.quantile(y, [0.2, 0.4, 0.6, 0.8])
        mid = (y >= q[1]) & (y <= q[2])
        tail = (y < q[0]) | (y > q[3])
        per[d] = {
            'mae': float(np.abs(x - y).mean() * 4),
            'pearson': float(np.corrcoef(x, y)[0, 1]) if x.std() > 1e-12 else 0.0,
            'ccc': float(2 * ((x - x.mean()) * (y - y.mean())).mean()
                         / (x.var() + y.var() + (x.mean() - y.mean()) ** 2 + 1e-12)),
            'r2': float(1 - ((y - x) ** 2).sum() / ((y - y.mean()) ** 2).sum()),
            'srcc': float(spearmanr(x, y).statistic),
            'sd_ratio': float(x.std() / (y.std() + 1e-12)),
            'bias': float((x - y).mean() * 4),
            'mid_mae': float(np.abs(x[mid] - y[mid]).mean() * 4),
            'tail_mae': float(np.abs(x[tail] - y[tail]).mean() * 4),
        }
    return {'mae': float(np.mean([v['mae'] for v in per.values()])),
            'pearson': float(np.mean([v['pearson'] for v in per.values()])),
            'ccc': float(np.mean([v['ccc'] for v in per.values()])),
            'r2': float(np.mean([v['r2'] for v in per.values()])),
            'srcc': float(np.mean([v['srcc'] for v in per.values()])),
            'sd_ratio': float(np.mean([v['sd_ratio'] for v in per.values()])),
            'bias': float(np.mean([v['bias'] for v in per.values()])),
            'mid_mae': float(np.mean([v['mid_mae'] for v in per.values()])),
            'tail_mae': float(np.mean([v['tail_mae'] for v in per.values()])),
            'per_dim': per}


@torch.inference_mode()
def predict(model, texts, tok, dev, bs=64, decode='corrected'):
    model.eval()
    out = []
    for i in range(0, len(texts), bs):
        b = tok(list(texts[i:i + bs]), padding=True, truncation=True, max_length=128, return_tensors='pt')
        b = {k: v.to(dev) for k, v in b.items()}
        logits = model(**b)
        if decode == 'corrected':
            p = decode_corrected(logits)
        elif decode == 'median':
            p = decode_median(logits)
        else:
            p = decode_expectation(logits)
        out.append(p.float().cpu())
    return torch.cat(out).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--budget', type=int, default=500, choices=(250, 500, 1000),
                    help='human-label budget; 500 reproduces the historical protocol')
    ap.add_argument('--protocol', choices=('v1', 'v2'), default='v2',
                    help='dataset protocol; v2 uses the frozen 6000-text pool')
    ap.add_argument('--arm', choices=('hs', 'hu', 'cs', 'cu'), required=True)
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--fold', type=int, required=True)
    ap.add_argument('--targets', type=Path, default=None)
    ap.add_argument('--out-dir', type=Path, required=True)
    ap.add_argument('--steps', type=int, default=3200)
    ap.add_argument('--batch-size', type=int, default=16)
    ap.add_argument('--lr', type=float, default=1e-5)
    ap.add_argument('--weight-decay', type=float, default=5e-4)
    ap.add_argument('--layer-decay', type=float, default=0.75)
    ap.add_argument('--lambda-u', type=float, default=0.25)
    ap.add_argument('--readout-steps', type=int, default=96)
    ap.add_argument('--readout-lr', type=float, default=5e-6)
    ap.add_argument('--readout-wd', type=float, default=0.01)
    ap.add_argument('--init', choices=('raw', 'uvr_v2', 'uvr_legacy'), default='raw')
    ap.add_argument('--device', default='cuda')
    a = ap.parse_args()
    out = a.out_dir.resolve()
    init = resolve_init(a.init, a.protocol)

    assert_v2_output(a.protocol, out)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(out)
    out.mkdir(parents=True, exist_ok=True)
    dev = torch.device(a.device)
    set_seed(1000 * a.seed + a.fold)

    P = BudgetProtocol(a.budget, a.seed, a.fold, protocol=a.protocol, init=a.init, target='gauss')
    lb = P.load_labels()
    tr, ho = P.student_unit()
    u_ids, u_texts = P.load_unlabeled()
    print(f'arm={a.arm} budget={a.budget} train={len(tr)} hold={len(ho)} unlabeled={len(u_ids)}', flush=True)
    target = None
    if a.arm in ('hu', 'cu'):
        if a.targets is None:
            a.targets = Path(P.hu_target_path)
        z = np.load(a.targets, allow_pickle=True)
        from artifact_meta import parse_meta, validate_meta, sha_file
        tmeta = parse_meta(str(z['meta']), 'hu_target')
        fused_path = P.fused_path()
        fz = np.load(fused_path, allow_pickle=True)
        fmeta = parse_meta(str(fz['meta']), 'fused')
        validate_meta(fmeta, P, {'init_kind': a.init, 'target': 'gauss',
                                 'init_sha256': init.weight_sha256}, name='fused')
        validate_meta(tmeta, P, {'kind': 'hu', 'fused_sha256': sha_file(fused_path),
                                 'teacher_sha256': fmeta.get('teacher_sha256'),
                                 'init_kind': a.init, 'init_sha256': init.weight_sha256},
                      name='hu_target')
        if list(z['u_ids']) != list(u_ids):
            raise SystemExit('H-U target u_ids order differs from protocol')
        target_np = np.asarray(z['target_raw'], dtype=np.float32)
        if target_np.shape != (len(u_ids), 3) or not np.isfinite(target_np).all():
            raise SystemExit(f'H-U target shape/value invalid: {target_np.shape}')
        if target_np.min() < 0 or target_np.max() > 1:
            raise SystemExit('H-U target outside normalized [0,1]')
        target = torch.tensor(target_np, device=dev, dtype=torch.float32)

    use_l1 = a.arm in ('cs', 'cu')
    tok = AutoTokenizer.from_pretrained(str(init.path), local_files_only=True, use_fast=True)
    model = HistVAD(init.path).to(dev)
    print(f'arm={a.arm} bins={K} head_params={sum(p.numel() for p in model.head.parameters())}', flush=True)
    opt = torch.optim.AdamW(param_groups(model, a.lr, a.layer_decay), weight_decay=a.weight_decay)
    lb_dl = DataLoader(GoldData(tr), batch_size=a.batch_size, shuffle=True, collate_fn=TextCollator(tok, 128),
                       generator=torch.Generator().manual_seed(31_000 + 100 * a.seed + a.fold))
    lb_it = iter(lb_dl)

    def collate(batch):
        idx = [i for i, _ in batch]
        t = tok([s for _, s in batch], padding=True, truncation=True, max_length=128, return_tensors='pt')
        return torch.tensor(idx), t

    if target is not None:
        u_dl = DataLoader(UTexts(u_texts), batch_size=a.batch_size, shuffle=True, collate_fn=collate,
                          generator=torch.Generator().manual_seed(19_000 + 100 * a.seed + a.fold))
        u_it = iter(u_dl)
    logs = []
    for step in range(a.steps):
        model.train()
        try:
            b, y, _ = next(lb_it)
        except StopIteration:
            lb_it = iter(lb_dl)
            b, y, _ = next(lb_it)
        b = {k: v.to(dev) for k, v in b.items()}
        y = y.to(dev)
        logits = model(**b)
        ce_s = F.l1_loss(decode_corrected(logits), y) if use_l1 else hist_loss(logits, y)
        loss = ce_s
        ce_u = 0.0
        if target is not None:
            try:
                idx, ub = next(u_it)
            except StopIteration:
                u_it = iter(u_dl)
                idx, ub = next(u_it)
            ub = {k: v.to(dev) for k, v in ub.items()}
            logits_u = model(**ub)
            tu = target[idx.to(dev)]
            ce_u_t = (F.l1_loss(decode_corrected(logits_u), tu) if use_l1
                      else hist_loss(logits_u, tu))
            loss = ce_s + a.lambda_u * ce_u_t
            ce_u = float(ce_u_t.detach())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
        opt.step()
        if (step + 1) % 400 == 0:
            logs.append({'step': step + 1, 'ce_s': float(ce_s.detach()), 'ce_u': ce_u, 'gnorm': gnorm})
            print(json.dumps(logs[-1]), flush=True)

    model.eval()
    base_ho = predict(model, ho['text'].tolist(), tok, dev, decode='corrected')
    diag_ho = predict(model, ho['text'].tolist(), tok, dev, decode='median')
    raw_ho = predict(model, ho['text'].tolist(), tok, dev, decode='expectation')
    torch.save({'model': model.state_dict(), 'arm': a.arm, 'seed': a.seed, 'fold': a.fold}, out / 'base.pth')

    ro = copy.deepcopy(model).to(dev)
    ro.train()
    opt2 = torch.optim.AdamW(ro.parameters(), lr=a.readout_lr, weight_decay=a.readout_wd)
    ro_dl = DataLoader(GoldData(tr), batch_size=a.batch_size, shuffle=True, collate_fn=TextCollator(tok, 128),
                       generator=torch.Generator().manual_seed(17_000 + a.fold))
    ro_it = iter(ro_dl)
    for _ in range(a.readout_steps):
        try:
            rb, ry, _ = next(ro_it)
        except StopIteration:
            ro_it = iter(ro_dl)
            rb, ry, _ = next(ro_it)
        rb = {k: v.to(dev) for k, v in rb.items()}
        ry = ry.to(dev)
        lg_r = ro(**rb)
        loss = F.l1_loss(decode_corrected(lg_r), ry) if use_l1 else hist_loss(lg_r, ry)
        opt2.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(ro.parameters(), 1.0)
        opt2.step()
    ro.eval()
    ro_ho = predict(ro, ho['text'].tolist(), tok, dev, decode='corrected')
    torch.save({'model': ro.state_dict(), 'arm': a.arm, 'seed': a.seed, 'fold': a.fold}, out / 'readout.pth')

    Y = ho[['V_norm', 'A_norm', 'D_norm']].to_numpy(np.float32)
    from artifact_meta import build_meta, config_sha
    meta = build_meta(P, init_kind=a.init, init_sha256=init.weight_sha256, target='gauss',
                      config_sha256=config_sha(vars(a)), arm=a.arm)
    rep = {'arm': a.arm, 'seed': a.seed, 'fold': a.fold, 'bins': K,
           'meta': meta, 'init_kind': a.init, 'init_sha256': init.weight_sha256,
           'base_metrics': metrics(Y, base_ho), 'metrics': metrics(Y, ro_ho),
           'diagnostic_median_metrics': metrics(Y, diag_ho),
           'diagnostic_raw_expectation_metrics': metrics(Y, raw_ho),
           'lambda_u': a.lambda_u, 'objective': 'l1' if use_l1 else 'ce',
           'n_params': sum(p.numel() for p in model.parameters()),
           'head_params': sum(p.numel() for p in model.head.parameters()),
           'train_log': logs,
           'config': {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(a).items()}}
    (out / 'result.json').write_text(json.dumps(rep, indent=2) + '\n')
    df = pd.DataFrame({'id': ho['id'], 'fold': a.fold})
    for i, d in enumerate(DIMS):
        df[f'y_{d}'] = Y[:, i]
        df[f'base_{d}'] = base_ho[:, i]
        df[f'raw_{d}'] = ro_ho[:, i]
        df[f'median_{d}'] = diag_ho[:, i]
    df.to_parquet(out / 'oof_predictions.parquet', index=False)
    print(f'DONE {a.arm} seed={a.seed} fold={a.fold} base={rep["base_metrics"]["mae"]:.6f} '
          f'readout={rep["metrics"]["mae"]:.6f} median={rep["diagnostic_median_metrics"]["mae"]:.6f}',
          flush=True)


if __name__ == '__main__':
    main()
