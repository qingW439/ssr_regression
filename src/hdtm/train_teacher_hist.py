#!/usr/bin/env python3
"""Distribution-regression teacher (HDT): same cross-fit split/budget as the b2 teacher,
but with the 60-bin histogram head + CE + boundary-corrected decoding.

Matched to the original teacher recipe (m1_recovery/xfit): 3200 steps, batch 16,
lr 1e-5, layer decay 0.75, then the same 96-step supervised readout (CE here),
predicting holdout / query / unlabeled exactly like m1_v2/xfit_predict.py.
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
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

REPO = Path(__file__).resolve().parents[2]
ASSETS = Path(os.environ.get('SSR_ASSETS', '/root/autodl-tmp/rankup_project'))
ROOT = ASSETS
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / 'src/hdtm'))
from semilearn.datasets.nlp_datasets.emobank import GoldData, TextCollator, read_gold  # noqa: E402
from scripts.vad_research.train_roberta_vad_supervised import RobertaVADRegressor, set_seed  # noqa: E402
from hist_loss import (K, HistHead, bin_centers, decode_corrected, decode_expectation, gaussian_target,
                       hist_loss)  # noqa: E402
from ablation_config import config, verify_sizes, output_path, ASSETS as DEFAULT_ASSETS
from budget_protocol import BudgetProtocol, _sha256_file, _sha256_list  # noqa: E402

DATA = ROOT / 'data/emobank_processed'
UVR = ROOT / 'pretrained/roberta-base-uvr-clean'
A = ROOT / 'm1_v2_assets'


class HistVAD(torch.nn.Module):
    def __init__(self, dropout=0.1):
        super().__init__()
        base = RobertaVADRegressor(str(UVR), dropout=dropout, offline=True)
        self.encoder = base.encoder
        self.dropout = base.dropout
        self.head = HistHead(self.encoder.config.hidden_size)

    def forward(self, **inputs):
        states = self.encoder(**inputs, return_dict=True).last_hidden_state
        m = inputs['attention_mask'].unsqueeze(-1).to(states.dtype)
        pooled = (states * m).sum(1) / m.sum(1).clamp_min(1)
        return self.head(self.dropout(pooled))


def target_distribution(y, mode, k=20):
    """q[B,3,k] for hard / linear targets in the normalised 0..1 space."""
    centers = (torch.arange(k, device=y.device, dtype=y.dtype) + 0.5) / k
    y = y.clamp(0, 1)
    if mode == 'hard':
        idx = ((y * k).floor().long()).clamp(0, k - 1)
        q = torch.zeros(*y.shape, k, device=y.device, dtype=y.dtype)
        q.scatter_(-1, idx.unsqueeze(-1), 1.0)
        return q
    if mode == 'ggl':
        # V/A: gaussian (gaussian_target), D: linear interpolation
        q = torch.zeros(*y.shape, k, device=y.device, dtype=y.dtype)
        q[:, 0:2] = gaussian_target(y[:, 0:2], k)
        yy = y[:, 2]
        pos = yy * k - 0.5
        lo = pos.floor().long()
        frac = (pos - lo).clamp(0, 1)
        lo_c = lo.clamp(0, k - 1)
        hi_c = (lo + 1).clamp(0, k - 1)
        qd = torch.zeros(yy.shape[0], k, device=y.device, dtype=y.dtype)
        qd.scatter_add_(-1, lo_c.unsqueeze(-1), (1 - frac).unsqueeze(-1))
        qd.scatter_add_(-1, hi_c.unsqueeze(-1), frac.unsqueeze(-1))
        q[:, 2] = qd
        return q
    pos = y * k - 0.5
    lo = pos.floor().long()
    frac = (pos - lo).clamp(0, 1)
    lo_c = lo.clamp(0, k - 1)
    hi_c = (lo + 1).clamp(0, k - 1)
    q = torch.zeros(*y.shape, k, device=y.device, dtype=y.dtype)
    q.scatter_add_(-1, lo_c.unsqueeze(-1), (1 - frac).unsqueeze(-1))
    q.scatter_add_(-1, hi_c.unsqueeze(-1), frac.unsqueeze(-1))
    return q


def ce_with_target(logits, q):
    return -(q * torch.log_softmax(logits, dim=-1)).sum(-1).mean()


def param_groups(model, base_lr, decay):
    n = len(model.encoder.encoder.layer)
    groups = [{'params': list(model.encoder.embeddings.parameters()), 'lr': base_lr * (decay ** n)}]
    for i, layer in enumerate(model.encoder.encoder.layer):
        groups.append({'params': list(layer.parameters()), 'lr': base_lr * (decay ** (n - 1 - i))})
    groups.append({'params': list(model.head.parameters()), 'lr': base_lr})
    return groups


@torch.inference_mode()
def predict_texts(model, texts, tok, dev, bs=64, decode='corrected'):
    model.eval()
    out = []
    for i in range(0, len(texts), bs):
        b = tok(list(texts[i:i + bs]), padding=True, truncation=True, max_length=128, return_tensors='pt')
        b = {k: v.to(dev) for k, v in b.items()}
        lg = model(**b)
        out.append((decode_corrected(lg) if decode == 'corrected' else decode_expectation(lg)).float().cpu())
    return torch.cat(out).numpy()


@torch.inference_mode()
def predict_unlabeled(model, texts, tok, dev, bs=64):
    """Return probabilities and their expectation from one forward per batch."""
    model.eval()
    batches = []
    for i in range(0, len(texts), bs):
        inputs = tok(list(texts[i:i + bs]), padding=True, truncation=True,
                     max_length=128, return_tensors='pt')
        logits = model(**{key: value.to(dev) for key, value in inputs.items()})
        batches.append(torch.softmax(logits, dim=-1).float().cpu())
    probs = torch.cat(batches)
    values = (probs * bin_centers(dtype=probs.dtype)).sum(-1)
    return values.numpy(), probs.numpy()


def main():
    recipe = config('teacher')
    ap = argparse.ArgumentParser()
    ap.add_argument('--assets', type=Path, default=None)
    ap.add_argument('--budget', type=int, default=500, choices=(250, 500, 1000),
                    help='human-label budget; 500 reproduces the historical protocol')
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--fold', type=int, required=True)
    teacher_mode = ap.add_mutually_exclusive_group(required=True)
    teacher_mode.add_argument('--j', type=int)
    teacher_mode.add_argument('--full-outer', action='store_true')
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--steps', type=int, default=recipe['steps'])
    ap.add_argument('--batch-size', type=int, default=recipe['batch_size'])
    ap.add_argument('--lr', type=float, default=recipe['lr'])
    ap.add_argument('--weight-decay', type=float, default=recipe['weight_decay'])
    ap.add_argument('--layer-decay', type=float, default=recipe['layer_decay'])
    ap.add_argument('--target', choices=('gauss', 'hard', 'linear', 'ggl'), default=recipe['target'])
    ap.add_argument('--readout-steps', type=int, default=recipe['readout_steps'])
    ap.add_argument('--readout-lr', type=float, default=recipe['readout_lr'])
    ap.add_argument('--readout-wd', type=float, default=recipe['readout_wd'])
    ap.add_argument('--device', default='cuda')
    a = ap.parse_args()
    started = time.monotonic()
    if a.full_outer:
        plan = config('ablation')
        if a.budget != plan['budget'] or any(
            getattr(a, key) != value for key, value in recipe.items() if hasattr(a, key)
        ):
            ap.error('ablation arguments differ from the frozen recipe')
    global UVR
    assets = a.assets or Path(os.environ.get('SSR_ASSETS', DEFAULT_ASSETS))
    UVR = assets / 'pretrained/roberta-base-uvr-clean'
    dev = torch.device(a.device)
    set_seed(1000 * a.seed + a.fold)

    P = BudgetProtocol(a.budget, a.seed, a.fold, root=assets)
    lb = P.load_labels()
    split = P.load_split()
    student_train, outer_holdout = P.student_unit()
    if a.full_outer:
        if a.out.suffix != '.npz':
            ap.error('--out must end in .npz')
        a.out = output_path(assets, a.out)
        tr = student_train
        ho = q = lb.iloc[:0]
    else:
        tr, ho, q = P.teacher_unit(a.j, lb=lb, split=split)
    verify_sizes(P, student_train, outer_holdout, None if a.full_outer else tr)
    print(f'teacher budget={a.budget} j={a.j} train={len(tr)} hold={len(ho)} query={len(q)}', flush=True)

    tok = AutoTokenizer.from_pretrained(str(UVR), local_files_only=True, use_fast=True)
    model = HistVAD().to(dev)
    opt = torch.optim.AdamW(param_groups(model, a.lr, a.layer_decay), weight_decay=a.weight_decay)
    dl = DataLoader(GoldData(tr), batch_size=a.batch_size, shuffle=True, collate_fn=TextCollator(tok, 128),
                    generator=torch.Generator().manual_seed(31_000 + 100 * a.seed + a.fold))
    it = iter(dl)
    for step in range(a.steps):
        model.train()
        try:
            b, y, _ = next(it)
        except StopIteration:
            it = iter(dl)
            b, y, _ = next(it)
        b = {k: v.to(dev) for k, v in b.items()}
        y = y.to(dev)
        logits = model(**b)
        loss = (hist_loss(logits, y) if a.target == 'gauss'
                else ce_with_target(logits, target_distribution(y, a.target)))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if (step + 1) % 800 == 0:
            print(json.dumps({'step': step + 1, 'ce': float(loss.detach())}), flush=True)

    model.train()
    opt2 = torch.optim.AdamW(model.parameters(), lr=a.readout_lr, weight_decay=a.readout_wd)
    ro_dl = DataLoader(GoldData(tr), batch_size=a.batch_size, shuffle=True, collate_fn=TextCollator(tok, 128),
                       generator=torch.Generator().manual_seed(17_000 + 100 * a.seed + a.fold))
    ro_it = iter(ro_dl)
    for _ in range(a.readout_steps):
        try:
            rb, ry, _ = next(ro_it)
        except StopIteration:
            ro_it = iter(ro_dl)
            rb, ry, _ = next(ro_it)
        rb = {k: v.to(dev) for k, v in rb.items()}
        ry = ry.to(dev)
        lg = model(**rb)
        loss = (hist_loss(lg, ry) if a.target == 'gauss'
                else ce_with_target(lg, target_distribution(ry, a.target)))
        opt2.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt2.step()

    model.eval()
    ho_pred = np.zeros((0, 3), np.float32) if a.full_outer else predict_texts(model, ho['text'].tolist(), tok, dev, decode='expectation')
    ho_pred_corr = np.zeros((0, 3), np.float32) if a.full_outer else predict_texts(model, ho['text'].tolist(), tok, dev, decode='corrected')
    base_h = ho_pred  # base and final predictions coincide after the readout
    q_pred = predict_texts(model, q['text'].tolist(), tok, dev) if len(q) else np.zeros((0, 3), np.float32)
    u_ids, u_texts = P.load_unlabeled()
    u_pred, u_probs = predict_unlabeled(model, u_texts, tok, dev)

    a.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(a.out, hold_ids=np.array(ho['id'].tolist(), dtype=object),
             train_ids=np.array(tr['id'].tolist(), dtype=object),
             hold_y=ho[['V_norm', 'A_norm', 'D_norm']].to_numpy(np.float32),
             hold_pred=ho_pred.astype(np.float32),
             hold_pred_corrected=ho_pred_corr.astype(np.float32),
             base_hold_pred=base_h.astype(np.float32),
             query_ids=np.array(q['id'].tolist(), dtype=object),
             query_y=q[['V_norm', 'A_norm', 'D_norm']].to_numpy(np.float32) if len(q) else np.zeros((0, 3), np.float32),
             query_pred=q_pred.astype(np.float32),
             u_ids=u_ids, u_pred=u_pred.astype(np.float32), u_probs=u_probs.astype(np.float32),
             budget=np.int64(a.budget), u_ids_sha256=np.array(P.u_ids_sha256()))
    if a.full_outer:
        checkpoint = a.out.with_suffix('.pth')
        with checkpoint.open('xb') as stream:
            torch.save({'model': model.state_dict()}, stream)
        identity = {
            'variant': 'single_teacher', 'protocol': P.phase, 'train_ids_sha256': _sha256_list(tr['id']),
            'unlabeled_ids_sha256': P.u_ids_sha256(), 'probability_file_sha256': _sha256_file(a.out),
            'init_sha256': _sha256_file(UVR / 'model.safetensors'),
            'device': torch.cuda.get_device_name(dev) if dev.type == 'cuda' else str(dev),
            'elapsed_seconds': time.monotonic() - started, 'fixed_parameters': recipe,
            'config': {key: str(value) if isinstance(value, Path) else value for key, value in vars(a).items()},
        }
        a.out.with_suffix('.json').write_text(json.dumps(identity, indent=2) + '\n')
        return
    resid = ho[['V_norm', 'A_norm', 'D_norm']].to_numpy(np.float32) - ho_pred
    print('DONE', a.out, 'budget', a.budget, 'hold_mae', float(np.abs(resid).mean() * 4),
          'pred_sd', ho_pred.std(0).round(4).tolist(), flush=True)


if __name__ == '__main__':
    main()

