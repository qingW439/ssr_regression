#!/usr/bin/env python3
"""Dimension-aware continuous emotion representation pretraining (P-CE / P-VAD).

Stage 1 of the M1 P-VAD experiment: on the 6657 unlabeled texts, train the encoder with
either (a) plain pseudo-label CE on the frozen fused teacher values (P-CE), or
(b) the same CE plus a per-dimension relation loss that aligns feature cosine similarities
with teacher emotion similarities (P-VAD).

Only the encoder weights are exported; the histogram head and the three projection heads are
discarded, so the downstream HDT-M model keeps its exact architecture.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer

A = Path(os.environ.get('SSR_ASSETS', '/root/autodl-tmp/rankup_project'))
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'src/hdtm'))
sys.path.insert(0, str(REPO))
from hist_loss import hist_loss  # noqa: E402
from semilearn.datasets.nlp_datasets.emobank import TextCollator  # noqa: E402
from scripts.vad_research.train_roberta_vad_supervised import RobertaVADRegressor, set_seed  # noqa: E402
from hist_loss import HistHead  # noqa: E402
from budget_protocol import BudgetProtocol, assert_v2_output
from initialization import resolve_init  # noqa: E402

DIMS = ('V', 'A', 'D')


class UTexts(Dataset):
    def __init__(self, texts):
        self.texts = texts

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, i):
        return i, self.texts[i]


class VADReprModel(torch.nn.Module):
    """Encoder + histogram head + three per-dimension projection heads."""

    def __init__(self, init_path, dropout=0.1):
        super().__init__()
        base = RobertaVADRegressor(str(init_path), dropout=dropout, offline=True)
        self.encoder = base.encoder
        self.dropout = base.dropout
        self.head = HistHead(self.encoder.config.hidden_size)
        d = self.encoder.config.hidden_size
        mk = lambda: torch.nn.Sequential(torch.nn.Linear(d, 128), torch.nn.GELU(), torch.nn.Linear(128, 64))
        self.proj = torch.nn.ModuleDict({k: mk() for k in DIMS})

    def forward(self, **inputs):
        states = self.encoder(**inputs, return_dict=True).last_hidden_state
        m = inputs['attention_mask'].unsqueeze(-1).to(states.dtype)
        pooled = (states * m).sum(1) / m.sum(1).clamp_min(1)
        logits = self.head(self.dropout(pooled))       # same path as HDT-M
        z = {k: F.normalize(self.proj[k](pooled), dim=-1) for k in DIMS}
        return logits, z

    @torch.no_grad()
    def pooled(self, **inputs):
        states = self.encoder(**inputs, return_dict=True).last_hidden_state
        m = inputs['attention_mask'].unsqueeze(-1).to(states.dtype)
        return (states * m).sum(1) / m.sum(1).clamp_min(1)


def param_groups(model, lr, decay):
    n = len(model.encoder.encoder.layer)
    groups = [{'params': list(model.encoder.embeddings.parameters()), 'lr': lr * (decay ** n)}]
    for i, layer in enumerate(model.encoder.encoder.layer):
        groups.append({'params': list(layer.parameters()), 'lr': lr * (decay ** (n - 1 - i))})
    groups.append({'params': list(model.head.parameters()), 'lr': lr})
    groups.append({'params': list(model.proj.parameters()), 'lr': lr})
    return groups


def relation_loss(z, q, sigma):
    """Per-dimension MSE between (1+cos)/2 feature similarity and teacher similarity."""
    if q.shape[0] < 2:
        losses = {d: z[d].sum() * 0.0 for d in DIMS}
        return sum(losses.values()) / 3.0, losses
    losses = {}
    b = q.shape[0]
    off = ~torch.eye(b, dtype=torch.bool, device=q.device)
    for i, d in enumerate(DIMS):
        delta = (q[:, i].unsqueeze(1) - q[:, i].unsqueeze(0)).abs()          # (B,B)
        target = torch.exp(-(delta ** 2) / (2 * sigma[i] ** 2))
        feat = (z[d] @ z[d].T + 1.0) / 2.0
        losses[d] = ((feat - target) ** 2)[off].mean()
    return (losses['V'] + losses['A'] + losses['D']) / 3.0, losses


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--budget', type=int, default=500, choices=(250, 500, 1000),
                    help='human-label budget; 500 reproduces the historical protocol')
    ap.add_argument('--protocol', choices=('v1', 'v2'), default='v2',
                    help='dataset protocol; v2 uses the frozen 6000-text pool')
    ap.add_argument('--mode', choices=('pce', 'pvad'), required=True)
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--fold', type=int, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--lambda-r', type=float, default=1.0)
    ap.add_argument('--epochs', type=int, default=1)
    ap.add_argument('--batch-size', type=int, default=16)
    ap.add_argument('--lr', type=float, default=1e-5)
    ap.add_argument('--weight-decay', type=float, default=5e-4)
    ap.add_argument('--layer-decay', type=float, default=0.75)
    ap.add_argument('--init', choices=('raw', 'uvr_v2', 'uvr_legacy'), default='raw')
    ap.add_argument('--device', default='cuda')
    a = ap.parse_args()
    init = resolve_init(a.init, a.protocol)

    assert_v2_output(a.protocol, a.out)
    dev = torch.device(a.device)
    set_seed(1000 * a.seed + a.fold)

    P = BudgetProtocol(a.budget, a.seed, a.fold, protocol=a.protocol, init=a.init, target='gauss')
    fused_path = P.fused_path()
    z = np.load(fused_path, allow_pickle=True)
    from artifact_meta import build_meta, meta_json, validate_meta, config_sha
    if 'meta' not in z.files and P.protocol == 'v2':
        raise SystemExit('fused cache lacks provenance metadata')
    if 'meta' in z.files and P.protocol == 'v2':
        validate_meta(json.loads(str(z['meta'])), P, {'init_kind': a.init, 'target': 'gauss',
                     'init_sha256': init.weight_sha256}, name='fused')
    u_ids = P.load_u_ids()
    assert list(z['u_ids']) == list(u_ids), 'u id mismatch'
    q_val = torch.tensor(z['u_value'], dtype=torch.float32, device=dev)
    sigma = [max(float(q_val[:, i].std()), 0.05) for i in range(3)]
    u_all = P.load_ulb().set_index('id')
    texts = [u_all.at[i, 'text'] for i in u_ids]
    print(f'pretrain budget={a.budget} mode={a.mode} unlabeled={len(u_ids)}', flush=True)

    tok = AutoTokenizer.from_pretrained(str(init.path), local_files_only=True, use_fast=True)
    model = VADReprModel(init.path).to(dev)
    opt = torch.optim.AdamW(param_groups(model, a.lr, a.layer_decay), weight_decay=a.weight_decay)
    dl = DataLoader(UTexts(texts), batch_size=a.batch_size, shuffle=True, drop_last=False,
                    collate_fn=lambda b: (torch.tensor([i for i, _ in b]), tok([t for _, t in b], padding=True,
                                                                               truncation=True, max_length=128,
                                                                               return_tensors='pt')),
                    generator=torch.Generator().manual_seed(19_000 + 100 * a.seed + a.fold))
    total_steps = a.epochs * len(dl)
    model.train()
    lam = a.lambda_r if a.mode == 'pvad' else 0.0
    logs, steps, t0 = [], 0, time.time()
    for ep in range(a.epochs):
        for idx, b in dl:
            b = {k: v.to(dev) for k, v in b.items()}
            logits, zfeat = model(**b)
            ce = hist_loss(logits, q_val[idx.to(dev)])
            if lam > 0:
                rel, per = relation_loss(zfeat, q_val[idx.to(dev)], sigma)
                loss = ce + lam * rel
            else:
                rel, per = torch.zeros((), device=dev), {d: torch.zeros((), device=dev) for d in DIMS}
                loss = ce
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
            opt.step()
            steps += 1
            if not bool(torch.isfinite(torch.as_tensor(float(loss))) and torch.isfinite(torch.as_tensor(float(ce))) and torch.isfinite(torch.as_tensor(float(gnorm)))):
                print(f'NONFINITE mode={a.mode} s={a.seed} f={a.fold} step={steps} bs={q_val.shape[0]}', flush=True)
                raise SystemExit(3)
            if steps % 50 == 0 or steps == 1 or steps == total_steps:
                logs.append({'step': steps, 'ce': float(ce.detach()), 'rel': float(rel.detach()),
                             'relV': float(per['V'].detach()), 'relA': float(per['A'].detach()),
                             'relD': float(per['D'].detach()), 'gnorm': gnorm})
                print(json.dumps(logs[-1]), flush=True)
    dt = time.time() - t0
    peak_mb = (torch.cuda.max_memory_allocated() / 2**20) if dev.type == 'cuda' else 0.0
    finite_enc = bool(all(torch.isfinite(v).all() for v in model.encoder.state_dict().values()))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    import hashlib
    def _sha(path):
        h = hashlib.sha256()
        with open(path, 'rb') as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b''):
                h.update(chunk)
        return h.hexdigest()
    meta = build_meta(P, init_kind=a.init, init_sha256=init.weight_sha256, target='gauss',
                      fused_sha256=_sha(fused_path), config_sha256=config_sha(vars(a)),
                      total_steps=total_steps, mode=a.mode)
    torch.save({'encoder': model.encoder.state_dict(), 'mode': a.mode, 'seed': a.seed, 'fold': a.fold,
                'budget': a.budget, 'init_kind': a.init, 'init_sha256': init.weight_sha256,
                'meta': meta,
                'total_steps': total_steps, 'peak_cuda_mb': peak_mb, 'finite_encoder': finite_enc,
                'sha_fused': _sha(fused_path), 'sha_uids': _sha(P.u_ids_path),
                'lambda_r': lam, 'sigma': sigma, 'steps': steps,
                'config': {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(a).items()}},
               a.out)
    print(json.dumps({'done': a.mode, 'budget': a.budget, 's': a.seed, 'f': a.fold, 'steps': steps, 'total_steps': total_steps,
                      'peak_cuda_mb': round(peak_mb, 1), 'finite_encoder': finite_enc, 'sec': round(dt, 1),
                      'sigma': [round(x, 4) for x in sigma], 'last': logs[-1] if logs else None}), flush=True)


if __name__ == '__main__':
    main()
