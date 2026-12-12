#!/usr/bin/env python3
"""Mean Teacher + RoBERTa-UVR (unified encoder), 500-label matched model.

Main training (3200 steps): L1 sup + 0.1 * min(t/1280,1) * MSE consistency.
Teacher is an EMA copy (decay 0.99); teacher is never back-propagated.
After main training the EMA teacher weights run the common 96-step L1 readout.
Saves base.pth (student), teacher.pth (EMA teacher), readout.pth (teacher+readout).
"""
import argparse
import copy
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import wq_paths

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer

A = wq_paths.DATASET_ROOT
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / 'src'))
sys.path.insert(0, str(REPO / 'src/hdtm'))
sys.path.insert(0, str(REPO / 'src/matched'))

from budget_protocol import BudgetProtocol  # noqa: E402
from semilearn.datasets.nlp_datasets.emobank import GoldData, TextCollator  # noqa: E402
from scripts.vad_research.train_roberta_vad_supervised import RobertaVADRegressor  # noqa: E402
from backbone import UVR, DIMS, set_seed, metrics  # noqa: E402

OUT_ROOT = wq_paths.OUTPUT_ROOT / 'formal' / 'lb500'


class UDS(Dataset):
    def __init__(self, texts):
        self.texts = texts

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, i):
        return self.texts[i]


def tokenize(tok, texts, dev, mask_prob):
    b = tok(list(texts), padding=True, truncation=True, max_length=128, return_tensors='pt')
    b = {k: v.to(dev) for k, v in b.items()}
    if mask_prob > 0:
        ids = b['input_ids']
        am = b['attention_mask']
        r = torch.rand(ids.shape, device=dev)
        mask = am.bool() & (ids > 3) & (r < mask_prob)
        b['input_ids'] = torch.where(mask, torch.full_like(ids, tok.mask_token_id), ids)
    return b


@torch.inference_mode()
def predict(model, texts, tok, dev, bs=64):
    model.eval()
    out = []
    for i in range(0, len(texts), bs):
        b = tok(list(texts[i:i + bs]), padding=True, truncation=True, max_length=128, return_tensors='pt')
        b = {k: v.to(dev) for k, v in b.items()}
        out.append(model(**b).float().cpu())
    return torch.cat(out).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--fold', type=int, required=True)
    ap.add_argument('--budget', type=int, default=500, choices=(250, 500, 1000))
    ap.add_argument('--save-base', type=int, default=1)
    ap.add_argument('--steps', type=int, default=3200)
    ap.add_argument('--batch-size', type=int, default=16)
    ap.add_argument('--lr', type=float, default=1e-5)
    ap.add_argument('--weight-decay', type=float, default=5e-4)
    ap.add_argument('--layer-decay', type=float, default=0.75)
    ap.add_argument('--ema-decay', type=float, default=0.99)
    ap.add_argument('--cons-weight', type=float, default=0.1)
    ap.add_argument('--warmup', type=int, default=1280)
    ap.add_argument('--readout-steps', type=int, default=96)
    ap.add_argument('--readout-lr', type=float, default=5e-6)
    ap.add_argument('--readout-wd', type=float, default=0.01)
    ap.add_argument('--device', default='cuda')
    a = ap.parse_args()

    dev = torch.device(a.device if torch.cuda.is_available() else 'cpu')
    set_seed(1000 * a.seed + a.fold)
    tok = AutoTokenizer.from_pretrained(str(UVR), local_files_only=True, use_fast=True)
    P = BudgetProtocol(a.budget, a.seed, a.fold)
    tr, ho = P.student_unit()
    _, u_texts = P.load_unlabeled()

    model = RobertaVADRegressor(str(UVR), dropout=0.1, offline=True).to(dev)
    teacher = copy.deepcopy(model)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    def param_groups():
        n = model.encoder.config.num_hidden_layers
        out = [{'params': list(model.encoder.embeddings.parameters()), 'lr': a.lr * (a.layer_decay ** n)}]
        for i, layer in enumerate(model.encoder.encoder.layer):
            out.append({'params': list(layer.parameters()), 'lr': a.lr * (a.layer_decay ** (n - 1 - i))})
        out.append({'params': list(model.head.parameters()), 'lr': a.lr})
        return out

    opt = torch.optim.AdamW(param_groups(), weight_decay=a.weight_decay)
    lb_dl = DataLoader(GoldData(tr), batch_size=a.batch_size, shuffle=True, collate_fn=TextCollator(tok, 128),
                       generator=torch.Generator().manual_seed(31_000 + 100 * a.seed + a.fold))
    ulb_dl = DataLoader(UDS(u_texts), batch_size=a.batch_size, shuffle=True,
                        generator=torch.Generator().manual_seed(19_000 + 100 * a.seed + a.fold))
    lit, uit = iter(lb_dl), iter(ulb_dl)

    for step in range(a.steps):
        model.train()
        try:
            b, y, _ = next(lit)
        except StopIteration:
            lit = iter(lb_dl)
            b, y, _ = next(lit)
        b = {k: v.to(dev) for k, v in b.items()}
        y = y.to(dev)
        sup = F.l1_loss(model(**b), y)

        try:
            ubatch = next(uit)
        except StopIteration:
            uit = iter(ulb_dl)
            ubatch = next(uit)
        uw = tokenize(tok, ubatch, dev, 0.0)
        us = tokenize(tok, ubatch, dev, 0.15)
        with torch.no_grad():
            tp = teacher(**uw)
        sp = model(**us)
        cons = F.mse_loss(sp, tp.detach())
        warm = min(step / max(1, a.warmup), 1.0)
        loss = sup + a.cons_weight * warm * cons
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        with torch.no_grad():
            for p_t, p_s in zip(teacher.parameters(), model.parameters()):
                p_t.data.mul_(a.ema_decay).add_(p_s.data, alpha=1.0 - a.ema_decay)
        if (step + 1) % 400 == 0:
            print(json.dumps({'step': step + 1, 'sup': float(sup), 'cons': float(cons)}), flush=True)

    # main-training (EMA teacher) OOF
    base_ho = predict(teacher, ho['text'].tolist(), tok, dev)
    out = A / 'matched' / 'formal' / f'lb{a.budget}' / 'mean_teacher' / f'mean_teacher_b{a.budget}_s{a.seed}_f{a.fold}'
    out.mkdir(parents=True, exist_ok=True)
    if a.save_base:
        torch.save({'model': model.state_dict(), 'steps': a.steps, 'ema_decay': a.ema_decay}, out / 'base.pth')
        torch.save({'model': teacher.state_dict(), 'steps': a.steps, 'ema_decay': a.ema_decay}, out / 'teacher.pth')

    # common 96-step L1 readout on the EMA teacher weights
    ro = copy.deepcopy(teacher).to(dev)
    for p in ro.parameters():
        p.requires_grad_(True)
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
    ro_ho = predict(ro, ho['text'].tolist(), tok, dev)
    torch.save({'model': ro.state_dict(), 'ema_decay': a.ema_decay, 'readout_steps': a.readout_steps}, out / 'readout.pth')

    Y = ho[['V_norm', 'A_norm', 'D_norm']].to_numpy(np.float32)
    df = pd.DataFrame({'id': ho['id'].astype(str), 'fold': a.fold})
    for i, d in enumerate(DIMS):
        df[f'y_{d}'] = Y[:, i]
        df[f'base_{d}'] = base_ho[:, i]
        df[f'raw_{d}'] = ro_ho[:, i]
    df.to_parquet(out / 'oof_predictions.parquet', index=False)

    rep = {
        'model': 'Mean Teacher', 'budget': a.budget, 'seed': a.seed, 'fold': a.fold,
        'encoder': str(UVR), 'steps': a.steps, 'batch_size': a.batch_size,
        'lr': a.lr, 'wd': a.weight_decay, 'layer_decay': a.layer_decay,
        'ema_decay': a.ema_decay, 'cons_weight': a.cons_weight, 'warmup': a.warmup,
        'readout_steps': a.readout_steps, 'readout_lr': a.readout_lr, 'readout_wd': a.readout_wd,
        'base_metrics': {'macro': metrics(Y, base_ho)[0], 'per_dim': metrics(Y, base_ho)[1]},
        'metrics': {'macro': metrics(Y, ro_ho)[0], 'per_dim': metrics(Y, ro_ho)[1]},
    }
    (out / 'result.json').write_text(json.dumps(rep, indent=2) + '\n')
    print(json.dumps({'model': 'Mean Teacher', 'seed': a.seed, 'fold': a.fold,
                      'base_mae': rep['base_metrics']['macro']['mae'],
                      'readout_mae': rep['metrics']['macro']['mae']}, indent=1))


if __name__ == '__main__':
    main()
