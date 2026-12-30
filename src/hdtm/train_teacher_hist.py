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
ASSETS = Path(os.environ.get('SSR_ASSETS', './assets'))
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
UVR = ROOT / ('pretrained/italian-bert-uvr' if ROOT.resolve().name=='02_EmoITA' else 'pretrained/roberta-base-uvr-clean')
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


@torch.no_grad()
def predict_bundle(model, ids, texts, expected_ids, tok, dev, bs=64):
    """Keep each ID attached to its position. One model call per batch."""
    ids, texts = list(ids), list(texts)
    if len(ids) != len(texts) or len(set(ids)) != len(ids) or ids != list(expected_ids):
        raise ValueError('prediction IDs missing, repeated or out of order')
    model.eval()
    batches = []
    for i in range(0, len(ids), bs):
        inputs = tok(texts[i:i + bs], padding=True, truncation=True,
                     max_length=128, return_tensors='pt')
        logits = model(**{key: value.to(dev) for key, value in inputs.items()}).float()
        if logits.shape != (min(bs, len(ids)-i), 3, K) or not torch.isfinite(logits).all():
            raise ValueError('bad teacher logits')
        prob = logits.softmax(-1)
        pred = (prob * bin_centers(device=dev, dtype=prob.dtype)).sum(-1)
        corrected = decode_corrected(logits)
        batches.append(tuple(x.cpu() for x in (prob, pred, corrected)))
    if batches:
        prob, pred, corrected = [torch.cat(items) for items in zip(*batches)]
        if (not torch.isfinite(corrected).all() or (corrected < 0).any() or (corrected > 1).any()
                or (prob < 0).any() or not torch.allclose(prob.sum(-1), torch.ones_like(pred), atol=2e-6, rtol=0)
                or not torch.allclose(pred, (prob * bin_centers()).sum(-1), atol=2e-6, rtol=0)):
            raise ValueError('teacher probability, expectation or corrected range invalid')
    else:
        prob, pred, corrected = torch.empty(0, 3, K), torch.empty(0, 3), torch.empty(0, 3)
    return dict(ids=np.array(ids, dtype=object), probs=prob.numpy(), pred=pred.numpy(),
                pred_corrected=corrected.numpy())


def predict_unlabeled(model, texts, tok, dev, bs=64):
    ids = range(len(texts))
    values = predict_bundle(model, ids, texts, ids, tok, dev, bs)
    return values['pred'], values['probs']


def checkpoint(path, model, stage, a):
    with path.open('xb') as stream:
        torch.save(dict(model=model.state_dict(), stage=stage, seed=a.seed, fold=a.fold,
                        budget=a.budget, teacher=a.j, steps=a.steps,
                        readout_steps=0 if stage == 'Base' else a.readout_steps), stream)


def snapshot(model, tok, dev, sets):
    data = {}
    for key, (ids, texts, expected) in sets.items():
        result = predict_bundle(model, ids, texts, expected, tok, dev)
        data.update({key+'_'+name: value for name, value in result.items()})
    return data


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
    UVR = assets / ('pretrained/italian-bert-uvr' if assets.resolve().name=='02_EmoITA' else 'pretrained/roberta-base-uvr-clean')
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

    u_ids, u_texts = P.load_unlabeled()
    groups = [set(df['id']) for df in (tr, ho, q, outer_holdout)] + [set(u_ids)]
    if any(a_ids & b_ids for i, a_ids in enumerate(groups) for b_ids in groups[i+1:]):
        raise ValueError('teacher split overlap')
    if set(outer_holdout['id']) != set(P.outer_hold_ids()):
        raise ValueError('outer mismatch')
    if not a.full_outer and set(ho['id']) != set(split['groups'][a.j]['hold_ids']):
        raise ValueError('inner hold mismatch')
    sets = {name: (df['id'], df['text'], lb.loc[lb.id.isin(df.id), 'id'])
            for name, df in [('hold', ho), ('query', q), ('outer', outer_holdout)]}
    sets['u'] = (u_ids, u_texts, P.load_u_ids())
    if a.out.suffix != '.npz':
        ap.error('--out must end in .npz')
    stages = a.out.with_suffix('.stages')
    if any(p.exists() or p.is_symlink() for p in
           (a.out, stages, a.out.with_suffix('.pth'), a.out.with_suffix('.json'))):
        raise FileExistsError(a.out)
    stages.mkdir(parents=True, exist_ok=False)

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

    model.eval()
    checkpoint(stages/'base.pth', model, 'Base', a)
    base = snapshot(model, tok, dev, sets)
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
    final_path = stages/'readout.pth'
    checkpoint(final_path, model, 'Final', a)
    final = snapshot(model, tok, dev, sets)
    if any(not np.array_equal(base[k], final[k]) for k in base if k.endswith('_ids')):
        raise ValueError('base/readout ID mismatch')
    # The evaluation-only sidecar is never opened by target construction.
    outer = {k: v for k, v in final.items() if k.startswith('outer_')}
    outer.update({'base_'+k: v for k, v in base.items() if k.startswith('outer_')})
    with (stages/'outer_eval_only.npz').open('xb') as stream:
        np.savez(stream, **outer)
    payload = {k: v for k, v in final.items() if not k.startswith('outer_')}
    payload.update({'base_'+k: v for k, v in base.items() if not k.startswith('outer_')})
    payload.update(train_ids=np.array(tr['id'], dtype=object),
                   hold_y=ho[['V_norm', 'A_norm', 'D_norm']].to_numpy(np.float32),
                   query_y=q[['V_norm', 'A_norm', 'D_norm']].to_numpy(np.float32),
                   budget=np.int64(a.budget), u_ids_sha256=np.array(P.u_ids_sha256()),
                   stage_schema=np.int64(2))
    with a.out.open('xb') as stream:
        np.savez(stream, **payload)
    identity = dict(variant='single_teacher' if a.full_outer else 'crossfit', protocol=P.phase,
                    train_ids_sha256=_sha256_list(tr['id']), unlabeled_ids_sha256=P.u_ids_sha256(),
                    probability_file_sha256=_sha256_file(a.out), init_sha256=_sha256_file(UVR/'model.safetensors'),
                    source_sha256=_sha256_file(Path(__file__)), stage_schema=2,
                    stage_hashes={p.name: _sha256_file(p) for p in
                                  (stages/'base.pth', final_path, stages/'outer_eval_only.npz')},
                    device=torch.cuda.get_device_name(dev) if dev.type == 'cuda' else str(dev),
                    elapsed_seconds=time.monotonic()-started, fixed_parameters=recipe,
                    config={k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()})
    if a.full_outer:
        # Retain the existing single-teacher checkpoint link without duplicating it.
        os.link(final_path, a.out.with_suffix('.pth'))
    with a.out.with_suffix('.json').open('x') as stream:
        json.dump(identity, stream, indent=2)
    print('DONE', a.out, 'budget', a.budget, 'schema', 2)


if __name__ == '__main__':
    main()
