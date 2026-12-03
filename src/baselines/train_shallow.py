#!/usr/bin/env python3
"""Shallow semi-supervised VAD: fixed 6-layer RoBERTa encoder (inference-depth cut).

Arms:
  sup6 : 6 layers (UVR embeddings + layers 0..5), supervised L1 only (no UUL)
  uul6 : same 6-layer model, U1 recipe with four-teacher target_raw and UUL 0.25

Everything else is the U1 protocol: same splits/data order/optimizer/budget,
same masked-mean pooling, same 2-layer regression head, same 96-step readout.
The truncation is a real architectural cut: only 6 layers are ever executed.
"""
import argparse
import copy
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer

REPO = Path(__file__).resolve().parents[2]
ASSETS = Path(os.environ.get('SSR_ASSETS', '/root/autodl-tmp/rankup_project'))
ROOT = ASSETS
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / 'src/hdtm'))
from budget_protocol import BudgetProtocol  # noqa: E402
from semilearn.datasets.nlp_datasets.emobank import GoldData, TextCollator  # noqa: E402
from scripts.vad_research.train_roberta_vad_supervised import set_seed  # noqa: E402

UVR = ROOT / 'pretrained/roberta-base-uvr-clean'
DIMS = ('V', 'A', 'D')


class UTexts(Dataset):
    def __init__(self, texts):
        self.texts = texts

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, i):
        return i, self.texts[i]


class ShallowVAD(nn.Module):
    def __init__(self, model_name, n_layers=6, dropout=0.1, offline=False):
        super().__init__()
        enc = AutoModel.from_pretrained(model_name, local_files_only=offline)
        enc.encoder.layer = nn.ModuleList(list(enc.encoder.layer)[:n_layers])
        enc.config.num_hidden_layers = n_layers
        self.encoder = enc
        h = enc.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Sequential(nn.Linear(h, h), nn.GELU(), nn.Linear(h, 3))

    def forward(self, **inputs):
        states = self.encoder(**inputs, return_dict=True).last_hidden_state
        m = inputs['attention_mask'].unsqueeze(-1).to(dtype=states.dtype)
        pooled = (states * m).sum(dim=1) / m.sum(dim=1).clamp_min(1)
        return self.head(self.dropout(pooled))


def param_groups(model, base_lr, decay):
    groups = [{'params': list(model.encoder.embeddings.parameters()), 'lr': base_lr * (decay ** 6)}]
    for i, layer in enumerate(model.encoder.encoder.layer):
        groups.append({'params': list(layer.parameters()), 'lr': base_lr * (decay ** (5 - i))})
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
def predict_texts(model, texts, tok, dev, bs=64):
    model.eval()
    out = []
    for i in range(0, len(texts), bs):
        b = tok(list(texts[i:i + bs]), padding=True, truncation=True, max_length=128, return_tensors='pt')
        b = {k: v.to(dev) for k, v in b.items()}
        out.append(model(**b).float().cpu())
    return torch.cat(out).numpy()


def bench(model, tok, texts, dev, bs=64, reps=20):
    model.eval()
    b = tok(list(texts[:bs]), padding=True, truncation=True, max_length=128, return_tensors='pt')
    b = {k: v.to(dev) for k, v in b.items()}
    with torch.inference_mode():
        for _ in range(3):
            model(**b)
        if dev.type == 'cuda':
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(reps):
            model(**b)
        if dev.type == 'cuda':
            torch.cuda.synchronize()
        dt = (time.perf_counter() - t0) / reps
    return {'batch': bs, 'reps': reps, 'ms_per_batch': dt * 1e3, 'texts_per_s': bs / dt}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arm', choices=('sup6', 'uul6'), required=True)
    ap.add_argument('--budget', type=int, choices=(250, 500, 1000), required=True)
    ap.add_argument('--seed', type=int, choices=(0, 1, 2), required=True)
    ap.add_argument('--fold', type=int, choices=(0, 1, 2, 3, 4), required=True)
    ap.add_argument('--targets', type=Path, default=None)
    ap.add_argument('--out-dir', type=Path, required=True)
    ap.add_argument('--n-layers', type=int, default=6)
    ap.add_argument('--steps', type=int, default=3200)
    ap.add_argument('--batch-size', type=int, default=16)
    ap.add_argument('--lr', type=float, default=1e-5)
    ap.add_argument('--weight-decay', type=float, default=5e-4)
    ap.add_argument('--layer-decay', type=float, default=0.75)
    ap.add_argument('--lambda-u', type=float, default=0.25)
    ap.add_argument('--readout-steps', type=int, default=96)
    ap.add_argument('--readout-lr', type=float, default=5e-6)
    ap.add_argument('--readout-wd', type=float, default=0.01)
    ap.add_argument('--device', default='cuda')
    a = ap.parse_args()
    out = a.out_dir.resolve()
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(out)
    out.mkdir(parents=True, exist_ok=True)
    if a.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable')
    dev = torch.device(a.device)
    set_seed(1000 * a.seed + a.fold)

    protocol = BudgetProtocol(a.budget, a.seed, a.fold, root=ROOT)
    protocol.validate()
    tr, ho = protocol.student_unit()
    u_ids, u_texts = protocol.load_unlabeled()
    init_manifest = json.loads((UVR / 'INIT_MANIFEST.json').read_text())
    h = hashlib.sha256()
    with (UVR / 'model.safetensors').open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            h.update(block)
    init_sha = h.hexdigest()
    if (init_sha != init_manifest['weight_sha256'] or
            init_manifest['corpus_ids_sha256'] != protocol.u_ids_sha256() or
            init_manifest['corpus_n'] != 6000 or init_manifest['optimizer_updates'] != 94 or
            not all(init_manifest[k] for k in ('no_labels','no_dev','no_test'))):
        raise ValueError('UVR-clean source or weight mismatch')
    target = None
    target_sha = None
    if a.arm == 'uul6':
        if a.targets is None or not a.targets.is_file():
            raise ValueError('UUL-6 requires a point-teacher target file')
        with np.load(a.targets, allow_pickle=True) as z:
            if (int(z['seed']), int(z['fold']), str(z['source'])) != (a.seed, a.fold, 'point'):
                raise ValueError('point target identity mismatch')
            if list(map(str,z['u_ids'])) != list(map(str,u_ids)):
                raise ValueError('U ID order mismatch')
            raw = np.asarray(z['target_raw'], dtype=np.float32)
            if raw.shape != (len(u_ids),3) or not np.isfinite(raw).all():
                raise ValueError('invalid target shape or values')
            target = torch.tensor(raw, device=dev)
        target_sha = hashlib.sha256(a.targets.read_bytes()).hexdigest()
    elif a.targets is not None:
        raise ValueError('SUP-6 must not receive teacher targets')

    tok = AutoTokenizer.from_pretrained(str(UVR), local_files_only=True, use_fast=True)
    model = ShallowVAD(str(UVR), n_layers=a.n_layers, dropout=0.1, offline=True).to(dev)
    n_total = sum(p.numel() for p in model.parameters())
    print(f'params total={n_total} layers={a.n_layers}', flush=True)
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
        loss_sup = F.l1_loss(model(**b), y)
        loss = loss_sup
        lu = 0.0
        if target is not None:
            try:
                idx, ub = next(u_it)
            except StopIteration:
                u_it = iter(u_dl)
                idx, ub = next(u_it)
            ub = {k: v.to(dev) for k, v in ub.items()}
            loss_u = F.l1_loss(model(**ub), target[idx.to(dev)])
            loss = loss_sup + a.lambda_u * loss_u
            lu = float(loss_u.detach())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if (step + 1) % 400 == 0:
            logs.append({'step': step + 1, 'sup': float(loss_sup.detach()), 'u': lu})
            print(json.dumps(logs[-1]), flush=True)

    model.eval()
    torch.save({'model': model.state_dict(), 'arm': a.arm, 'budget': a.budget, 'seed': a.seed,
                'fold': a.fold, 'n_layers': a.n_layers, 'init_weight_sha256': init_sha,
                'u_ids_sha256': protocol.u_ids_sha256(), 'target_sha256': target_sha}, out / 'base.pth')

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
        loss = F.l1_loss(ro(**rb), ry)
        opt2.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(ro.parameters(), 1.0)
        opt2.step()
    ro.eval()
    ro_ho = predict_texts(ro, ho['text'].tolist(), tok, dev)
    base_ho = predict_texts(model, ho['text'].tolist(), tok, dev)
    torch.save({'model': ro.state_dict(), 'arm': a.arm, 'budget': a.budget, 'seed': a.seed,
                'fold': a.fold, 'n_layers': a.n_layers, 'init_weight_sha256': init_sha,
                'u_ids_sha256': protocol.u_ids_sha256(), 'target_sha256': target_sha}, out / 'readout.pth')

    if dev.type == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    lat = bench(ro, tok, ho['text'].tolist(), dev, reps=20 if dev.type == 'cuda' else 1)
    peak_mb = torch.cuda.max_memory_allocated() / 2 ** 20 if dev.type == 'cuda' else 0.0
    Y = ho[['V_norm', 'A_norm', 'D_norm']].to_numpy(np.float32)
    rep = {'arm': a.arm, 'budget': a.budget, 'seed': a.seed, 'fold': a.fold, 'n_layers': a.n_layers,
           'u_ids_sha256': protocol.u_ids_sha256(), 'init_weight_sha256': init_sha,
           'target_sha256': target_sha, 'n_train': len(tr), 'n_hold': len(ho), 'n_unlabeled': len(u_ids),
           'base_metrics': metrics(Y, base_ho), 'metrics': metrics(Y, ro_ho),
           'n_params': n_total, 'lambda_u': a.lambda_u,
           'inference': {**lat, 'peak_mem_mb': peak_mb},
           'train_log': logs,
           'config': {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(a).items()}}
    (out / 'result.json').write_text(json.dumps(rep, indent=2) + '\n')
    df = pd.DataFrame({'id': ho['id'], 'fold': a.fold})
    for i, d in enumerate(DIMS):
        df[f'y_{d}'] = Y[:, i]
        df[f'base_{d}'] = base_ho[:, i]
        df[f'raw_{d}'] = ro_ho[:, i]
    df.to_parquet(out / 'oof_predictions.parquet', index=False)
    print(f'DONE {a.arm} seed={a.seed} fold={a.fold} base={rep["base_metrics"]["mae"]:.6f} '
          f'readout={rep["metrics"]["mae"]:.6f} ms={lat["ms_per_batch"]:.2f} peak={peak_mb:.0f}MB', flush=True)


if __name__ == '__main__':
    main()
