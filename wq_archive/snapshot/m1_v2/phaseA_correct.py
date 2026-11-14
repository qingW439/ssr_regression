#!/usr/bin/env python3
"""Phase A: residual structure diagnostic on held-out labeled queries.

Compares raw f_j, global median residual, VRRC local intercept, U-U graph
propagation, and a degree/distribution-preserving permutation control.
All corrections are estimated only from H_j anchors and the real U pool.
"""
import argparse, json
from pathlib import Path
import numpy as np, pandas as pd, torch

ROOT = Path('/root/autodl-tmp/rankup_project')
A = ROOT/'m1_v2_assets'; DATA = ROOT/'data/emobank_processed'
DIMS = ('V','A','D')


def metrics(Y, P):
    P = np.clip(P, 0.0, 1.0)
    per = {}
    for i, d in enumerate(DIMS):
        y, x = Y[:, i], P[:, i]
        per[d] = {
            'mae': float(np.abs(x-y).mean()*4),
            'ccc': float(2*((x-x.mean())*(y-y.mean())).mean()/(x.var()+y.var()+(x.mean()-y.mean())**2+1e-12)),
            'bias': float((x-y).mean()*4),
            'sd': float(x.std()),
        }
    return {'macro_mae': float(np.mean([v['mae'] for v in per.values()])),
            'macro_ccc': float(np.mean([v['ccc'] for v in per.values()])),
            'per_dim': per}


def local_intercept(q_feat, bank_feat, bank_res, k=50, tau=0.1, shrink=0.5):
    """VRRC Local Intercept: softmax cosine weights over k labeled anchors."""
    sim = q_feat @ bank_feat.T
    kk = min(k, bank_feat.shape[0])
    topv, topi = sim.topk(kk, dim=1)
    w = torch.softmax(topv / tau, dim=1)
    r = bank_res[topi]                       # [n,k,3]
    c = (w.unsqueeze(-1) * r).sum(1) / w.sum(1, keepdim=True).clamp_min(1e-9)
    return shrink * c, topv[:, 0]


def build_ugraph(feat, k=10):
    n = feat.shape[0]
    S = feat @ feat.T
    S.fill_diagonal_(-1e4)
    topv, topi = S.topk(min(k, n-1), dim=1)
    adj = torch.zeros((n, n), dtype=torch.bool, device=feat.device)
    adj.scatter_(1, topi, True)
    mutual = adj & adj.T
    mutual.fill_diagonal_(False)
    W = torch.where(mutual, torch.clamp(S, min=0.0), torch.zeros_like(S))
    row = W.sum(1, keepdim=True)
    P = W / row.clamp_min(1e-9)
    return P, (row.squeeze(1) > 0)


def propagate(d, P, beta=0.25):
    return (1.0 - beta) * d + beta * (P @ d)


def query_graph(q_feat, u_feat, d_u, k=10, beta=0.25, d_q=None):
    """Query reads correction from its k U neighbours with the same row-normalized rule."""
    sim = q_feat @ u_feat.T
    kk = min(k, u_feat.shape[0])
    topv, topi = sim.topk(kk, dim=1)
    w = torch.clamp(topv, min=0.0)
    w = w / w.sum(1, keepdim=True).clamp_min(1e-9)
    neigh = (w.unsqueeze(-1) * d_u[topi]).sum(1)
    cov = (topv[:, 0] > 0).float()
    if d_q is None:
        return neigh, cov
    return (1.0 - beta) * d_q + beta * neigh, cov


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--fold', type=int, required=True)
    ap.add_argument('--k-anchor', type=int, default=50)
    ap.add_argument('--tau', type=float, default=0.1)
    ap.add_argument('--shrink', type=float, default=0.5)
    ap.add_argument('--k-uu', type=int, default=10)
    ap.add_argument('--beta', type=float, default=0.25)
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    dev = torch.device('cuda')
    split = json.loads((A/'splits'/f'A_s{a.seed}_f{a.fold}'/'split.json').read_text())
    lb = pd.read_parquet(DATA/f'lb500_s{a.seed}/train_lb.parquet')
    lb = lb.reset_index(drop=True)
    F = torch.tensor(np.load(A/f'lb_s{a.seed}_feat.npy'), device=dev)
    Uf = torch.tensor(np.load(A/'u_feat.npy'), device=dev)
    u_ids = np.load(A/'u_ids.npy', allow_pickle=True)
    id2row = {k: i for i, k in enumerate(lb['id'])}
    q_ids = split['query_ids']
    qid2pos = {k: i for i, k in enumerate(q_ids)}
    qi = np.array([id2row[i] for i in q_ids])
    Yq = lb.iloc[qi][['V_norm','A_norm','D_norm']].to_numpy(np.float32)
    Fq = F[qi]

    preds, directs, graphs, perms, resids = [], [], [], [], []
    affines = []
    cov_q, cov_u = [], []
    for j in range(4):
        d = np.load(A/'xfit'/f'A_s{a.seed}_f{a.fold}_j{j}.npz', allow_pickle=True)
        assert set(d['query_ids']) == set(q_ids), (j, 'query id set mismatch')
        order = np.array([qid2pos[str(k)] for k in d['query_ids']])
        qp = np.empty_like(d['query_pred']); qp[order] = d['query_pred']
        preds.append(torch.tensor(qp, device=dev))
        hi = np.array([id2row[i] for i in d['hold_ids']])
        Yh = torch.tensor(d['hold_y'], device=dev)
        Ph = torch.tensor(d['hold_pred'], device=dev)
        r = Yh - Ph
        resids.append(r)
        # global affine fitted on H_j (per-dim slope/intercept), applied to Q
        qa = preds[-1].clone()
        for di in range(3):
            aa, bb = np.polyfit(Ph[:, di].cpu().numpy(), Yh[:, di].cpu().numpy(), 1)
            qa[:, di] = float(aa) * qa[:, di] + float(bb)
        affines.append(qa)
        # direct local intercept, anchors = H_j only
        dq, _ = local_intercept(Fq, F[hi], r, a.k_anchor, a.tau, a.shrink)
        directs.append(dq)
        # U direct correction with the same f_j residuals
        du, _ = local_intercept(Uf, F[hi], r, a.k_anchor, a.tau, a.shrink)
        # U-U graph propagation
        P, cov = build_ugraph(Uf, a.k_uu)
        cov_u.append(cov.float().mean())
        dug = propagate(du, P, a.beta)
        dqg, cq = query_graph(Fq, Uf, dug, a.k_uu, a.beta, dq)
        graphs.append(dqg); cov_q.append(cq)
        # permutation control: permute U corrections, keep graph and distribution
        g = torch.Generator(device=dev).manual_seed(20261114 + 100*a.seed + a.fold + j)
        perm = torch.randperm(len(du), generator=g, device=dev)
        dup = du[perm]
        dugp = propagate(dup, P, a.beta)
        dqp, _ = query_graph(Fq, Uf, dugp, a.k_uu, a.beta, dq)
        perms.append(dqp)
        print(f'j{j} direct|d|={float(dq.abs().mean()*4):.4f} graph|d|={float(dqg.abs().mean()*4):.4f} '
              f'perm|d|={float(dqp.abs().mean()*4):.4f} cov={float(cov.float().mean()):.3f}', flush=True)

    Pp = torch.stack(preds).mean(0)
    Pa = torch.stack(affines).mean(0)
    Pd = torch.stack([preds[j] + directs[j] for j in range(4)]).mean(0)
    Pg = torch.stack([preds[j] + graphs[j] for j in range(4)]).mean(0)
    Pm = torch.stack([preds[j] + perms[j] for j in range(4)]).mean(0)
    R = torch.cat(resids, 0).median(0).values
    Pmed = Pp + R

    out = {'config': vars(a), 'n_query': len(q_ids), 'n_u': len(u_ids),
           'u_graph_coverage': float(torch.stack(cov_u).mean()),
           'query_cover': float(torch.stack(cov_q).mean()),
           'pred_sd': {d: float(Pp[:, i].std()) for i, d in enumerate(DIMS)},
           'results': {}}
    names = {'raw': Pp, 'global_median': Pmed, 'global_affine': Pa,
             'vrr_local_intercept': Pd, 'u_graph': Pg, 'u_graph_permuted': Pm}
    for n, P in names.items():
        out['results'][n] = metrics(Yq, P.detach().cpu().numpy())
    # global median correction magnitude
    out['global_median_residual'] = {d: float(R[i]*4) for i, d in enumerate(DIMS)}
    # paired deltas vs raw per query id
    raw_ae = np.abs(Pp.cpu().numpy()-Yq).mean(1)*4
    rows = []
    for n, P in names.items():
        ae = np.abs(P.cpu().numpy()-Yq).mean(1)*4
        rows.append({'method': n, 'macro_mae': float(ae.mean()), 'n': len(ae)})
        out['results'][n]['delta_mae_vs_raw'] = float(ae.mean() - raw_ae.mean())
        out['results'][n]['wins_vs_raw'] = int((ae < raw_ae).sum())
        out['results'][n]['ties_vs_raw'] = int((ae == raw_ae).sum())
    df = pd.DataFrame({'id': q_ids})
    for n, P in names.items():
        arr = P.detach().cpu().numpy()
        for i, d in enumerate(DIMS):
            df[f'{n}_{d}'] = arr[:, i]
    for i, d in enumerate(DIMS):
        df[f'y_{d}'] = Yq[:, i]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out.with_suffix('.csv'), index=False)
    a.out.write_text(json.dumps(out, indent=2, default=str) + '\n')
    print(json.dumps({n: {'mae': round(v['macro_mae'], 6), 'ccc': round(v['macro_ccc'], 4)}
                      for n, v in out['results'].items()}, indent=1))
    print('WROTE', a.out)


if __name__ == '__main__':
    main()
