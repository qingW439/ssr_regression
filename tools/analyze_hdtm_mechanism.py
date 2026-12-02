#!/usr/bin/env python3
"""HDT-M mechanism analysis: losses, gradient geometry, residuals by emotion range."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

REPO = Path(__file__).resolve().parents[1]
A = Path('/root/autodl-tmp/rankup_project')
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / 'src/hdtm'))
from budget_protocol import BudgetProtocol  # noqa: E402
from semilearn.datasets.nlp_datasets.emobank import GoldData, TextCollator  # noqa: E402
from scripts.vad_research.train_roberta_vad_supervised import RobertaVADRegressor  # noqa: E402
from hist_loss import HistHead, decode_corrected, gaussian_target, hist_loss  # noqa: E402

DIMS = ('V', 'A', 'D')


class HistVAD(torch.nn.Module):
    def __init__(self):
        super().__init__()
        base = RobertaVADRegressor(str(A / 'pretrained/roberta-base-uvr-clean'), dropout=0.1, offline=True)
        self.encoder = base.encoder
        self.dropout = base.dropout
        self.head = HistHead(self.encoder.config.hidden_size)

    def forward(self, **inputs):
        states = self.encoder(**inputs, return_dict=True).last_hidden_state
        m = inputs['attention_mask'].unsqueeze(-1).to(states.dtype)
        pooled = (states * m).sum(1) / m.sum(1).clamp_min(1)
        return self.head(self.dropout(pooled))


def flat_grad(loss, params):
    grads = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
    return torch.cat([(g if g is not None else torch.zeros_like(p)).reshape(-1) for g, p in zip(grads, params)])


def load_run(P, arm='hdtm'):
    d = P.student_dir(arm)
    rep = json.loads((d / 'result.json').read_text())
    state = torch.load(d / 'readout.pth', map_location='cpu', weights_only=False)['model']
    model = HistVAD().to('cuda')
    model.load_state_dict(state)
    model.eval()
    return model, rep, pd.read_parquet(d / 'oof_predictions.parquet')


def residual_table(df, unit, budget):
    rows = []
    for d in DIMS:
        y = df[f'y_{d}'].to_numpy(float)
        p = df[f'raw_{d}'].to_numpy(float)
        q = np.quantile(y, [0.2, 0.4, 0.6, 0.8])
        groups = {'q1_low': y <= q[0], 'q2': (y > q[0]) & (y <= q[1]),
                  'q3': (y > q[1]) & (y <= q[3]), 'q5_high': y > q[3],
                  'tail': (y < q[0]) | (y > q[3]), 'mid': (y >= q[1]) & (y <= q[2])}
        for name, m in groups.items():
            if m.sum() == 0:
                continue
            rows.append({'budget': budget, 'unit': unit, 'dim': d, 'range': name, 'n': int(m.sum()),
                         'mae': float(np.abs(p[m] - y[m]).mean() * 4),
                         'bias': float((p[m] - y[m]).mean() * 4),
                         'sd_ratio': float(p[m].std() / (y[m].std() + 1e-12))})
        rows.append({'budget': budget, 'unit': unit, 'dim': d, 'range': 'all', 'n': len(y),
                     'mae': float(np.abs(p - y).mean() * 4), 'bias': float((p - y).mean() * 4),
                     'sd_ratio': float(p.std() / (y.std() + 1e-12)),
                     'pearson': float(np.corrcoef(p, y)[0, 1]) if p.std() > 1e-12 else 0.0})
    return rows


def grad_table(P, model, unit, budget, steps=8):
    tr, _ = P.student_unit()
    u_ids, u_texts = P.load_unlabeled()
    z = np.load(P.fused_path(), allow_pickle=True)
    q_val = torch.tensor(z['u_value'], dtype=torch.float32)
    tok = __import__('transformers').AutoTokenizer.from_pretrained(
        str(A / 'pretrained/roberta-base-uvr-clean'), local_files_only=True, use_fast=True)
    lb_dl = DataLoader(GoldData(tr), batch_size=16, shuffle=True, collate_fn=TextCollator(tok, 128),
                       generator=torch.Generator().manual_seed(123))
    u_dl = DataLoader(list(range(len(u_texts))), batch_size=16, shuffle=True,
                      generator=torch.Generator().manual_seed(456))
    params = [p for p in model.parameters() if p.requires_grad]
    rows = []
    lb_it, u_it = iter(lb_dl), iter(u_dl)
    for _ in range(steps):
        try:
            b, y, _ = next(lb_it)
        except StopIteration:
            lb_it = iter(lb_dl); b, y, _ = next(lb_it)
        try:
            idxs = next(u_it)
        except StopIteration:
            u_it = iter(u_dl); idxs = next(u_it)
        utexts = [u_texts[i] for i in idxs]
        b = {k: v.to('cuda') for k, v in b.items()}; y = y.to('cuda')
        ub = tok(utexts, padding=True, truncation=True, max_length=128, return_tensors='pt')
        ub = {k: v.to('cuda') for k, v in ub.items()}
        uidx = [u_ids.index(t) if False else None for t in []]
        # map by text via a dict built outside would be faster; here indices are recovered from order
        logits = model(**b)
        ls = hist_loss(logits, y)
        # per-dimension supervised CE
        t = gaussian_target(y)
        logp = F.log_softmax(logits, dim=-1)
        per_dim = [float((-(t[:, i] * logp[:, i]).sum(-1)).mean()) for i in range(3)]
        gs = flat_grad(ls, params)
        model.zero_grad(set_to_none=True)
        logits_u = model(**ub)
        # match batch by text: q_val is indexed by protocol order
        pos = torch.tensor(idxs, device='cuda')
        tu = gaussian_target(q_val[pos.cpu()].to('cuda'))
        lu = (-(tu * F.log_softmax(logits_u, dim=-1)).sum(-1)).mean()
        gu = flat_grad(lu, params)
        model.zero_grad(set_to_none=True)
        rows.append({'budget': budget, 'unit': unit,
                     'ce_s': float(ls), 'ce_u': float(lu), 'ce_s_dim_V': per_dim[0],
                     'ce_s_dim_A': per_dim[1], 'ce_s_dim_D': per_dim[2],
                     'grad_s_norm': float(gs.norm()), 'grad_u_norm': float(gu.norm()),
                     'grad_cos': float(F.cosine_similarity(gs, gu, dim=0)),
                     'grad_ratio_u_over_s': float(gu.norm() / gs.norm().clamp_min(1e-12))})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--budget', type=int, choices=(250, 500, 1000), required=True)
    ap.add_argument('--units', default='dev')
    ap.add_argument('--out', type=Path, default=A / 'm1_report')
    ap.add_argument('--grad-steps', type=int, default=8)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    units = [(0, 1), (1, 2), (2, 3)] if a.units == 'dev' else \
        [(s, f) for s in range(3) for f in range(5)]
    losses, res, grads = [], [], []
    for s, f in units:
        P = BudgetProtocol(a.budget, s, f)
        d = P.student_dir('hdtm')
        if not (d / 'result.json').is_file():
            continue
        rep = json.loads((d / 'result.json').read_text())
        unit = f's{s}f{f}'
        for row in rep.get('train_log', []):
            losses.append({'budget': a.budget, 'unit': unit, **row})
        model, rep, df = load_run(P)
        res += residual_table(df, unit, a.budget)
        if a.grad_steps > 0:
            grads += grad_table(P, model, unit, a.budget, a.grad_steps)
        del model
        torch.cuda.empty_cache()
    if losses:
        pd.DataFrame(losses).to_csv(a.out / f'MECH_LOSS_b{a.budget}.csv', index=False)
    pd.DataFrame(res).to_csv(a.out / f'MECH_RESIDUAL_b{a.budget}.csv', index=False)
    summary = {'budget': a.budget, 'n_units': len(units)}
    if res:
        d = pd.DataFrame(res)
        summary['residual_all'] = d[d['range'] == 'all'].groupby('dim')[['mae', 'bias', 'sd_ratio']].mean().round(6).to_dict('index')
    if grads:
        g = pd.DataFrame(grads)
        g.to_csv(a.out / f'MECH_GRAD_b{a.budget}.csv', index=False)
        summary['grad'] = {k: round(float(v), 6) for k, v in g[['grad_s_norm', 'grad_u_norm', 'grad_cos', 'grad_ratio_u_over_s']].mean().items()}
    (a.out / f'MECH_SUMMARY_b{a.budget}.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
