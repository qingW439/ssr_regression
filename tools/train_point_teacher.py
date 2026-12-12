#!/usr/bin/env python3
"""V1 point-regression xfit teacher on the clean protocol.

Reconstructs the V1 teacher recipe: 3200 steps L1, batch 16, lr 1e-5, wd 5e-4,
layer decay 0.75, then a 96-step supervised readout; predicts holdout and the
6000 unlabeled texts.  No labels/DEV/TEST are used beyond TRAIN.
"""
import argparse
import copy
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / 'src/hdtm'))
from semilearn.datasets.nlp_datasets.emobank import GoldData, TextCollator
from scripts.vad_research.train_roberta_vad_supervised import RobertaVADRegressor, set_seed
from budget_protocol import BudgetProtocol

A = Path(os.environ.get('WQ_PROJECT_ROOT', '/root/autodl-tmp/rankup_project'))
E = A / '01_EmoBank'
UVR = E / 'pretrained/roberta-base-uvr-clean'


def param_groups(model, base_lr, decay):
    n = len(model.encoder.encoder.layer)
    groups = [{'params': list(model.encoder.embeddings.parameters()), 'lr': base_lr * (decay ** n)}]
    for i, layer in enumerate(model.encoder.encoder.layer):
        groups.append({'params': list(layer.parameters()), 'lr': base_lr * (decay ** (n - 1 - i))})
    groups.append({'params': list(model.head.parameters()), 'lr': base_lr})
    return groups


@torch.inference_mode()
def predict(model, texts, tok, dev):
    model.eval()
    out = []
    for i in range(0, len(texts), 64):
        b = tok(texts[i:i + 64], padding=True, truncation=True, max_length=128, return_tensors='pt')
        b = {k: v.to(dev) for k, v in b.items()}
        out.append(model(**b).float().cpu())
    return torch.cat(out).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--budget', type=int, default=500)
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--fold', type=int, required=True)
    ap.add_argument('--j', type=int, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--steps', type=int, default=3200)
    ap.add_argument('--batch-size', type=int, default=16)
    ap.add_argument('--lr', type=float, default=1e-5)
    ap.add_argument('--weight-decay', type=float, default=5e-4)
    ap.add_argument('--layer-decay', type=float, default=0.75)
    ap.add_argument('--readout-steps', type=int, default=96)
    ap.add_argument('--readout-lr', type=float, default=5e-6)
    ap.add_argument('--readout-wd', type=float, default=0.01)
    ap.add_argument('--device', default='cuda')
    a = ap.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    P = BudgetProtocol(a.budget, a.seed, a.fold)
    tr, ho, _ = P.teacher_unit(a.j)
    u_ids, u_texts = P.load_unlabeled()
    dev = torch.device(a.device)
    set_seed(1000 * a.seed + a.fold)
    tok = __import__('transformers').AutoTokenizer.from_pretrained(str(UVR), local_files_only=True, use_fast=True)
    model = RobertaVADRegressor(str(UVR), dropout=0.1, offline=True).to(dev)
    opt = torch.optim.AdamW(param_groups(model, a.lr, a.layer_decay), weight_decay=a.weight_decay)
    dl = DataLoader(GoldData(tr), batch_size=a.batch_size, shuffle=True,
                    collate_fn=TextCollator(tok, 128),
                    generator=torch.Generator().manual_seed(31_000 + 100 * a.seed + a.fold))
    it = iter(dl)
    logs = []
    for step in range(a.steps):
        model.train()
        try:
            b, y, _ = next(it)
        except StopIteration:
            it = iter(dl)
            b, y, _ = next(it)
        b = {k: v.to(dev) for k, v in b.items()}
        y = y.to(dev)
        loss = F.l1_loss(model(**b), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if (step + 1) % 400 == 0:
            logs.append({'step': step + 1, 'l1': float(loss.detach())})
            print(json.dumps(logs[-1]), flush=True)
    torch.save({'model': model.state_dict(), 'arm': 'point', 'seed': a.seed,
                'fold': a.fold, 'j': a.j, 'steps': a.steps}, a.out.parent / f'base_j{a.j}.pth')
    ro = copy.deepcopy(model).to(dev)
    ro.train()
    opt2 = torch.optim.AdamW(ro.parameters(), lr=a.readout_lr, weight_decay=a.readout_wd)
    rdl = DataLoader(GoldData(tr), batch_size=a.batch_size, shuffle=True,
                     collate_fn=TextCollator(tok, 128),
                     generator=torch.Generator().manual_seed(17_000 + a.fold))
    rit = iter(rdl)
    for _ in range(a.readout_steps):
        try:
            rb, ry, _ = next(rit)
        except StopIteration:
            rit = iter(rdl)
            rb, ry, _ = next(rit)
        rb = {k: v.to(dev) for k, v in rb.items()}
        ry = ry.to(dev)
        loss = F.l1_loss(ro(**rb), ry)
        opt2.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(ro.parameters(), 1.0)
        opt2.step()
    torch.save({'model': ro.state_dict(), 'arm': 'point', 'seed': a.seed,
                'fold': a.fold, 'j': a.j, 'readout_steps': a.readout_steps},
               a.out.parent / f'readout_j{a.j}.pth')
    ho_pred = predict(ro, ho['text'].tolist(), tok, dev)
    u_pred = predict(ro, u_texts, tok, dev)
    np.savez(a.out, train_ids=np.array(tr['id'].tolist(), dtype=object),
             hold_ids=np.array(ho['id'].tolist(), dtype=object),
             hold_y=ho[['V_norm', 'A_norm', 'D_norm']].to_numpy(np.float32),
             hold_pred=ho_pred.astype(np.float32),
             u_ids=np.array(u_ids, dtype=object), u_pred=u_pred.astype(np.float32),
             seed=a.seed, fold=a.fold, j=a.j, steps=a.steps)
    print(json.dumps({'out': str(a.out), 'n_u': len(u_ids), 'steps': a.steps,
                      'readout_steps': a.readout_steps}, indent=2))


if __name__ == '__main__':
    main()
