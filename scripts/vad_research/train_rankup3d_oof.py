#!/usr/bin/env python3
"""RankUp-3D OOF control under the frozen 5-fold label-budget protocol.

This is a fold-isolated adaptation of `train_rankup3d.py`:

* labeled train = the fold's student training labels (budget - 50/100);
* unlabeled pool = the protocol's frozen 6000 IDs (same texts/order as M1);
* a fixed-budget supervised P1 warm start is trained on the *same* fold labels
  (no dev early stopping, no dev model selection);
* RankUp/RDA/GCF then run for a fixed number of steps; the final checkpoint is
  evaluated once on the outer holdout and written as OOF predictions.

The method's internal hyper-parameters (ARC/RDA/retrieval calibration) are kept
from the formal RankUp-3D recipe.  Only the data protocol is matched to M1.
"""
from __future__ import annotations

import argparse
import hashlib
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr
from torch import nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer

REPO = Path(__file__).resolve().parents[2]
A = Path('/root/autodl-tmp/rankup_project')
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / 'src/hdtm'))
from semilearn.datasets.nlp_datasets.emobank import (  # noqa: E402
    DIMENSIONS, NORM_COLUMNS, GoldData, TextCollator,
)
from scripts.emobank.train_emobank_supervised import metric_report  # noqa: E402
from scripts.vad_research.train_roberta_vad_supervised import set_seed  # noqa: E402
from scripts.vad_research.retrieval_bank import RetrievalBank  # noqa: E402
from scripts.vad_research.local_pl_calib import local_calibrate  # noqa: E402
from budget_protocol import BudgetProtocol  # noqa: E402

DIMS = ('V', 'A', 'D')


class RankUpVAD(nn.Module):
    def __init__(self, model_name, dropout=0.1, offline=True):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name, local_files_only=offline)
        hidden = self.encoder.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, 3))
        self.arc = nn.Linear(hidden, 6)

    def pooled(self, **inputs):
        states = self.encoder(**inputs, return_dict=True).last_hidden_state
        m = inputs['attention_mask'].unsqueeze(-1).to(dtype=states.dtype)
        return (states * m).sum(1) / m.sum(1).clamp_min(1)

    def forward(self, **inputs):
        h = self.dropout(self.pooled(**inputs))
        return self.head(h), self.arc(h).view(-1, 3, 2)


def pair_logits(arc, d):
    a = arc[:, d, :]
    return a.unsqueeze(0) - a.unsqueeze(1)


def soft_ce(logits, target):
    return -(target * F.log_softmax(logits, dim=-1)).sum(-1)


def label_pair_targets(y):
    t = (1.0 + torch.sign(y.unsqueeze(0) - y.unsqueeze(1))) / 2.0
    return torch.stack([t, 1.0 - t], dim=-1)


def mask_tokens(tokens, tokenizer, prob):
    ids = tokens['input_ids'].clone()
    special = set(tokenizer.all_special_ids)
    keep = torch.ones_like(ids, dtype=torch.bool)
    for sid in special:
        keep &= ids != sid
    m = keep & (torch.rand(ids.shape, device=ids.device) < prob)
    ids[m] = tokenizer.mask_token_id
    out = dict(tokens)
    out['input_ids'] = ids
    return out


def rda_align(pseudo_raw, sorted_lb):
    n = pseudo_raw.shape[0]
    cdf_p = np.linspace(0, 1, n)
    out = torch.empty_like(pseudo_raw)
    for d in range(3):
        cdf_t = np.linspace(0, 1, sorted_lb.shape[0])
        vals = np.interp(cdf_p, cdf_t, sorted_lb[:, d].numpy())
        order = torch.argsort(pseudo_raw[:, d])
        out[order, d] = torch.tensor(vals, dtype=pseudo_raw.dtype, device=pseudo_raw.device)
    return out


@torch.inference_mode()
def encode_texts(encoder, texts, tokenizer, device, max_length=128, bs=64):
    feats = []
    for i in range(0, len(texts), bs):
        tok = tokenizer(list(texts[i:i + bs]), padding=True, truncation=True,
                        max_length=max_length, return_tensors='pt')
        tok = {k: v.to(device) for k, v in tok.items()}
        st = encoder(**tok, return_dict=True).last_hidden_state
        m = tok['attention_mask'].unsqueeze(-1).to(dtype=st.dtype)
        feats.append(F.normalize((st * m).sum(1) / m.sum(1).clamp_min(1), dim=-1).cpu())
    return torch.cat(feats)


@torch.no_grad()
def ema_step(teacher, student, alpha):
    for t, s in zip(teacher.parameters(), student.parameters()):
        t.lerp_(s.detach(), 1.0 - alpha)
    for t, s in zip(teacher.buffers(), student.buffers()):
        if t.is_floating_point():
            t.lerp_(s.detach(), 1.0 - alpha)
        else:
            t.copy_(s)


class UnlabeledTexts(Dataset):
    def __init__(self, texts, ids):
        self.texts, self.ids = texts, ids

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, i):
        return self.texts[i], self.ids[i]


def forever(loader):
    while True:
        for batch in loader:
            yield batch


def metrics(y, p):
    per = {}
    for i, d in enumerate(DIMS):
        yy, xx = y[:, i], p[:, i]
        per[d] = {'mae': float(np.abs(xx - yy).mean() * 4),
                  'ccc': float(2 * ((xx - xx.mean()) * (yy - yy.mean())).mean()
                               / (xx.var() + yy.var() + (xx.mean() - yy.mean()) ** 2 + 1e-12)),
                  'pearson': float(np.corrcoef(xx, yy)[0, 1]) if xx.std() > 1e-12 else 0.0,
                  'srcc': float(spearmanr(xx, yy).statistic),
                  'r2': float(1 - ((yy - xx) ** 2).sum() / ((yy - yy.mean()) ** 2).sum())}
    macro = {k: float(np.mean([per[d][k] for d in DIMS])) for k in ('mae', 'ccc', 'pearson', 'srcc', 'r2')}
    macro['per_dim'] = per
    return macro


@torch.inference_mode()
def predict(model, frame, tok, device, bs=64):
    model.eval()
    out = []
    for i in range(0, len(frame), bs):
        b = tok(frame['text'].tolist()[i:i + bs], padding=True, truncation=True, max_length=128,
                return_tensors='pt')
        b = {k: v.to(device) for k, v in b.items()}
        out.append(model(**b)[0].float().cpu())
    return torch.cat(out).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--budget', type=int, default=250, choices=(250, 500, 1000))
    ap.add_argument('--seed', type=int, choices=(0, 1, 2), required=True)
    ap.add_argument('--fold', type=int, choices=(0, 1, 2, 3, 4), required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--pretrain-path', type=Path, required=True)
    ap.add_argument('--p1-steps', type=int, default=3200)
    ap.add_argument('--p1-lr', type=float, default=1e-5)
    ap.add_argument('--p1-batch-size', type=int, default=16)
    ap.add_argument('--steps', type=int, default=160)
    ap.add_argument('--batch-size', type=int, default=16)
    ap.add_argument('--ulb-batch-size', type=int, default=64)
    ap.add_argument('--lr', type=float, default=5e-6)
    ap.add_argument('--weight-decay', type=float, default=0.01)
    ap.add_argument('--arc-loss-ratio', type=float, default=0.05)
    ap.add_argument('--arc-ulb-ratio', type=float, default=1.0)
    ap.add_argument('--p-cutoff', type=float, default=0.95)
    ap.add_argument('--pl-calib', choices=('none', 'local'), default='local')
    ap.add_argument('--knn-k', type=int, default=20)
    ap.add_argument('--knn-alpha', type=float, default=0.4)
    ap.add_argument('--knn-tau', type=float, default=0.1)
    ap.add_argument('--knn-c0', type=float, default=0.3)
    ap.add_argument('--filter', choices=('arc', 'gcf', 'none'), default='gcf')
    ap.add_argument('--gcf-views', type=int, default=3)
    ap.add_argument('--gcf-tau', type=float, default=0.05)
    ap.add_argument('--eval-knn-alpha', type=float, default=0.4)
    ap.add_argument('--eval-knn-k', type=int, default=20)
    ap.add_argument('--eval-scale', type=float, default=1.2)
    ap.add_argument('--ema-decay', type=float, default=0.99)
    ap.add_argument('--unsup-warmup', type=float, default=0.4)
    ap.add_argument('--ulb-loss-ratio', type=float, default=1.0)
    ap.add_argument('--mask-prob', type=float, default=0.15)
    ap.add_argument('--dropout', type=float, default=0.1)
    ap.add_argument('--device', default='cuda')
    a = ap.parse_args()

    out = a.out.resolve()
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(out)
    out.mkdir(parents=True, exist_ok=True)
    if a.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable')
    device = torch.device(a.device)
    set_seed(1000 * a.seed + a.fold)

    P = BudgetProtocol(a.budget, a.seed, a.fold)
    P.validate()
    tr, ho = P.student_unit()
    u_ids, u_texts = P.load_unlabeled()
    init_dir = a.pretrain_path.resolve()
    if init_dir != (A / 'pretrained/roberta-base-uvr-clean').resolve():
        raise ValueError(f'clean RankUp requires UVR-clean initialization: {init_dir}')
    init_manifest = json.loads((init_dir / 'INIT_MANIFEST.json').read_text())
    h = hashlib.sha256()
    with (init_dir / 'model.safetensors').open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            h.update(block)
    init_sha256 = h.hexdigest()
    if (init_sha256 != init_manifest['weight_sha256'] or
            init_manifest['corpus_n'] != 6000 or
            init_manifest['corpus_ids_sha256'] != P.u_ids_sha256() or
            init_manifest['optimizer_updates'] != 94 or
            not all(init_manifest[k] for k in ('no_labels','no_dev','no_test'))):
        raise ValueError('UVR-clean source or weight mismatch')
    print(f'rankup-oof budget={a.budget} s={a.seed} f={a.fold} train={len(tr)} hold={len(ho)} '
          f'unlabeled={len(u_ids)}', flush=True)

    tok = AutoTokenizer.from_pretrained(str(a.pretrain_path.resolve()), local_files_only=True, use_fast=True)
    model = RankUpVAD(str(a.pretrain_path.resolve()), dropout=a.dropout, offline=True).to(device)
    if device.type == 'cuda':
        model.encoder.gradient_checkpointing_enable()
    t_start = time.time()

    # ---- fixed-budget supervised P1 on the fold's own 200/400 labels
    if a.p1_steps > 0:
        opt = torch.optim.AdamW(model.parameters(), lr=a.p1_lr, weight_decay=5e-4)
        dl = DataLoader(GoldData(tr), batch_size=a.p1_batch_size, shuffle=True,
                        collate_fn=TextCollator(tok, 128),
                        generator=torch.Generator().manual_seed(31_000 + 100 * a.seed + a.fold))
        it = iter(dl)
        for step in range(a.p1_steps):
            try:
                b, y, _ = next(it)
            except StopIteration:
                it = iter(dl)
                b, y, _ = next(it)
            b = {k: v.to(device) for k, v in b.items()}
            y = y.to(device)
            opt.zero_grad(set_to_none=True)
            pred, _ = model(**b)
            loss = F.l1_loss(pred, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if (step + 1) % 800 == 0:
                print(json.dumps({'p1_step': step + 1, 'l1': float(loss)}), flush=True)
    p1_time = time.time() - t_start
    torch.save({'model': model.state_dict(), 'phase': 'p1', 'budget': a.budget,
                'seed': a.seed, 'fold': a.fold, 'p1_steps': a.p1_steps,
                'init_weight_sha256': init_sha256}, out / 'p1.pth')

    teacher = copy.deepcopy(model).to(device)
    teacher.requires_grad_(False)
    teacher.eval()
    optim = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)

    lb_dl = DataLoader(GoldData(tr), batch_size=a.batch_size, shuffle=True, collate_fn=TextCollator(tok, 128),
                       generator=torch.Generator().manual_seed(17_000 + a.seed))
    ulb_ds = UnlabeledTexts(u_texts, u_ids)
    def ulb_collate(batch):
        texts, ids = zip(*batch)
        return (tok(list(texts), padding=True, truncation=True, max_length=128, return_tensors='pt'),
                list(ids))

    ulb_dl = DataLoader(ulb_ds, batch_size=a.ulb_batch_size, shuffle=True,
                        collate_fn=ulb_collate,
                        generator=torch.Generator().manual_seed(19_000 + a.seed))

    l_feat = l_y = u_feat = ho_feat = None
    bank = None
    if a.pl_calib == 'local' or a.eval_knn_alpha > 0:
        l_feat = encode_texts(model.encoder, tr['text'].tolist(), tok, device).to(device)
        l_y = torch.tensor(tr.loc[:, list(NORM_COLUMNS)].to_numpy(dtype=np.float32), device=device)
        bank = RetrievalBank(l_feat, l_y)
        if a.pl_calib == 'local':
            u_feat = encode_texts(model.encoder, u_texts, tok, device).to(device)

    id2row = {k: i for i, k in enumerate(u_ids)}
    pseudo_raw = None
    if a.pl_calib == 'rda':
        chunks = []
        with torch.inference_mode():
            for i in range(0, len(u_texts), a.ulb_batch_size):
                bt = tok(u_texts[i:i + a.ulb_batch_size], padding=True, truncation=True,
                         max_length=128, return_tensors='pt')
                bt = {k: v.to(device) for k, v in bt.items()}
                chunks.append(teacher(**bt)[0].cpu())
        pseudo_raw = torch.cat(chunks)
        sorted_lb = torch.sort(torch.tensor(tr.loc[:, list(NORM_COLUMNS)].to_numpy(dtype=np.float32)))[0]
        pseudo_refine = rda_align(pseudo_raw, sorted_lb)

    t_rank = time.time()
    lb_iter = forever(lb_dl)
    ulb_iter = forever(ulb_dl)
    history = []
    for step in range(1, a.steps + 1):
        model.train()
        lb_tok, lb_y, _ = next(lb_iter)
        lb_tok = {k: v.to(device) for k, v in lb_tok.items()}
        lb_y = lb_y.to(device)
        ulb_tok_w, ulb_ids = next(ulb_iter)
        ulb_tok_w = {k: v.to(device) for k, v in ulb_tok_w.items()}
        ulb_tok_s = mask_tokens(ulb_tok_w, tok, a.mask_prob)

        optim.zero_grad(set_to_none=True)
        reg_lb, arc_lb = model(**lb_tok)
        loss = F.l1_loss(reg_lb, lb_y)
        arc_sup = torch.zeros((), device=device)
        for d in range(3):
            pl = pair_logits(arc_lb, d)
            arc_sup = arc_sup + soft_ce(pl, label_pair_targets(lb_y[:, d])).mean()
        arc_sup = arc_sup / 3.0

        with torch.no_grad():
            reg_t_w, arc_t_w = teacher(**ulb_tok_w)
        reg_s, arc_s = model(**ulb_tok_s)
        rows = torch.tensor([id2row[i] for i in ulb_ids], device=device)

        if a.pl_calib == 'rda':
            pseudo_raw[rows.cpu()] = reg_t_w.detach().cpu()
            if step % 32 == 0:
                pseudo_refine = rda_align(pseudo_raw, sorted_lb)
            target = pseudo_refine[rows.cpu()].to(device)
        elif a.pl_calib == 'local':
            target = local_calibrate(reg_t_w.detach(), u_feat[rows], bank,
                                     k=a.knn_k, tau=a.knn_tau, alpha=a.knn_alpha, c0=a.knn_c0)
        else:
            target = reg_t_w.detach()

        warm = min(step / max(1.0, a.unsup_warmup * a.steps), 1.0)
        if a.filter == 'gcf':
            views = []
            for _ in range(a.gcf_views):
                rv, _ = model(**ulb_tok_w)
                views.append(rv)
            views = torch.stack(views)
            reg_weak = views.mean(0)
            weight = torch.exp(-views.std(0, unbiased=False) / a.gcf_tau)
        else:
            reg_weak, _ = model(**ulb_tok_w)
            weight = None
        unsup = ((reg_weak - target).abs() * (weight if weight is not None else 1.0)).mean()

        arc_unsup = torch.zeros((), device=device)
        for d in range(3):
            tp = pair_logits(arc_t_w, d)
            prob = torch.softmax(tp, dim=-1)
            conf, pseudo = prob.max(-1)
            m = conf > a.p_cutoff
            if m.sum() == 0:
                continue
            sp = pair_logits(arc_s, d)
            onehot = F.one_hot(pseudo, 2).to(sp.dtype)
            ce = -(onehot * F.log_softmax(sp, -1)).sum(-1)
            arc_unsup = arc_unsup + (ce * m).sum() / m.sum().clamp_min(1.0)
        arc_unsup = arc_unsup / 3.0
        total = loss + warm * a.ulb_loss_ratio * unsup + a.arc_loss_ratio * (arc_sup + a.arc_ulb_ratio * arc_unsup)
        if not torch.isfinite(total):
            raise RuntimeError('nonfinite loss')
        total.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optim.step()
        ema_step(teacher, model, a.ema_decay)
        if step % 32 == 0 or step == a.steps:
            history.append({'step': step, 'train_loss': float(total.detach()),
                            'sup_l1': float(loss.detach()),
                            'unsup_l1': float(unsup.detach())})
            print(json.dumps(history[-1]), flush=True)
    rank_time = time.time() - t_rank
    del teacher

    torch.save({'model': model.state_dict(), 'phase': 'final', 'budget': a.budget,
                'seed': a.seed, 'fold': a.fold, 'steps': a.steps,
                'p1_steps': a.p1_steps, 'init_weight_sha256': init_sha256},
               out / 'final.pth')
    final_pred = predict(model, ho, tok, device)
    p1_model = copy.deepcopy(model)
    p1_ck = torch.load(out / 'p1.pth', map_location='cpu', weights_only=False)
    p1_model.load_state_dict(p1_ck['model'])
    p1_ho = predict(p1_model, ho, tok, device)
    if a.eval_knn_alpha > 0:
        ho_feat = encode_texts(p1_model.encoder, ho['text'].tolist(), tok, device).to(device)
    del p1_model, p1_ck
    if a.eval_knn_alpha > 0:
        pt = local_calibrate(torch.tensor(final_pred, device=device), ho_feat, bank,
                             k=a.eval_knn_k, tau=a.knn_tau, alpha=a.eval_knn_alpha, c0=a.knn_c0)
        final_pred = pt.cpu().numpy()
    if a.eval_scale != 1.0:
        final_pred = final_pred.mean(0) + (final_pred - final_pred.mean(0)) * a.eval_scale

    Y = ho[['V_norm', 'A_norm', 'D_norm']].to_numpy(np.float32)
    rep = {'model': 'RankUp-3D', 'budget': a.budget, 'seed': a.seed, 'fold': a.fold,
           'metrics': metrics(Y, final_pred), 'p1_metrics': metrics(Y, p1_ho),
           'history': history,
           'n_params': int(sum(p.numel() for p in model.parameters())),
           'cost_sec': {'p1': round(p1_time, 1), 'rankup': round(rank_time, 1)},
           'n_train': len(tr), 'n_hold': len(ho), 'n_unlabeled': len(u_ids),
           'u_ids_sha256': P.u_ids_sha256(), 'init_weight_sha256': init_sha256,
           'holdout_evaluations_during_training': 0,
           'config': {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(a).items()}}
    (out / 'result.json').write_text(json.dumps(rep, indent=2) + '\n')
    df = pd.DataFrame({'id': ho['id'].values, 'fold': a.fold})
    for i, d in enumerate(DIMS):
        df[f'y_{d}'] = Y[:, i]
        df[f'raw_{d}'] = final_pred[:, i]
        df[f'p1_{d}'] = p1_ho[:, i]
    df.to_parquet(out / 'oof_predictions.parquet', index=False)
    print(f'DONE rankup-oof s{a.seed} f{a.fold} p1={rep["p1_metrics"]["mae"]:.6f} '
          f'final={rep["metrics"]["mae"]:.6f} ccc={rep["metrics"]["ccc"]:.4f}', flush=True)


if __name__ == '__main__':
    main()
