#!/usr/bin/env python3
"""Build Phase B fixed pseudo targets: raw, VRRC-direct, U-U graph, permutation."""
import argparse, json
from pathlib import Path
import numpy as np, pandas as pd, torch

ROOT = Path('/root/autodl-tmp/rankup_project')
A = ROOT/'m1_v2_assets'; DATA = ROOT/'data/emobank_processed'
DIMS = ('V','A','D')


def local_intercept(q_feat, bank_feat, bank_res, k=50, tau=0.1, shrink=0.5):
    sim = q_feat @ bank_feat.T
    kk = min(k, bank_feat.shape[0])
    topv, topi = sim.topk(kk, dim=1)
    w = torch.softmax(topv / tau, dim=1)
    c = (w.unsqueeze(-1) * bank_res[topi]).sum(1) / w.sum(1, keepdim=True).clamp_min(1e-9)
    return shrink * c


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
    split = json.loads((A/'splits'/f'B_s{a.seed}_f{a.fold}'/'split.json').read_text())
    lb = pd.read_parquet(DATA/f'lb500_s{a.seed}/train_lb.parquet').reset_index(drop=True)
    F = torch.tensor(np.load(A/f'lb_s{a.seed}_feat.npy'), device=dev)
    Uf = torch.tensor(np.load(A/'u_feat.npy'), device=dev)
    u_ids = np.load(A/'u_ids.npy', allow_pickle=True)
    u_all = pd.read_parquet(DATA/'lb500_s0/train_ulb.parquet').set_index('id')
    u_texts = [u_all.at[i, 'text'] for i in u_ids]
    label_texts = set(lb['text'])
    dup_mask = torch.tensor([t in label_texts for t in u_texts], device=dev, dtype=torch.bool)
    print('duplicate-text U rows', int(dup_mask.sum()), flush=True)

    preds, directs, graphs, perms, resids = [], [], [], [], []
    affines = []
    P, cov = build_ugraph(Uf, a.k_uu)
    print('U graph coverage', float(cov.float().mean()), 'nodes_with_neighbors', float(cov.float().sum()), flush=True)
    for j in range(4):
        z = np.load(A/'xfit'/f'B_s{a.seed}_f{a.fold}_j{j}.npz', allow_pickle=True)
        hi = np.array([i for i, k in enumerate(lb['id']) if k in set(z['hold_ids'])])
        assert list(lb.iloc[hi]['id']) == list(z['hold_ids']), 'anchor order mismatch'
        preds.append(torch.tensor(z['u_pred'], device=dev))
        Yh = torch.tensor(z['hold_y'], device=dev); Ph = torch.tensor(z['hold_pred'], device=dev)
        r = Yh - Ph
        resids.append(r)
        # global affine fit on H_j, applied to the same f_j's U predictions
        qa = preds[-1].clone()
        for di in range(3):
            aa, bb = np.polyfit(Ph[:, di].cpu().numpy(), Yh[:, di].cpu().numpy(), 1)
            qa[:, di] = float(aa) * qa[:, di] + float(bb)
        affines.append(qa)
        du = local_intercept(Uf, F[hi], r, a.k_anchor, a.tau, a.shrink)
        du = torch.where(dup_mask.unsqueeze(-1), torch.zeros_like(du), du)
        directs.append(du)
        dg = propagate(du, P, a.beta)
        graphs.append(dg)
        g = torch.Generator(device=dev).manual_seed(20261114 + 100*a.seed + a.fold + j)
        perm = torch.randperm(len(du), generator=g, device=dev)
        dp = propagate(du[perm], P, a.beta)
        perms.append(dp)
        print(f'j{j} |d|={float(du.abs().mean()*4):.4f} |dg|={float(dg.abs().mean()*4):.4f} '
              f'|dp|={float(dp.abs().mean()*4):.4f}', flush=True)

    Pp = torch.stack(preds).mean(0)
    targets = {
        'raw': Pp,
        'affine': torch.stack(affines).mean(0),
        'direct': torch.stack([preds[j] + directs[j] for j in range(4)]).mean(0),
        'graph': torch.stack([preds[j] + graphs[j] for j in range(4)]).mean(0),
        'perm': torch.stack([preds[j] + perms[j] for j in range(4)]).mean(0),
    }
    targets = {k: torch.clamp(v, 0.0, 1.0) for k, v in targets.items()}
    R = torch.cat(resids, 0)
    out = {'seed': a.seed, 'fold': a.fold, 'n_u': len(u_ids), 'n_dup_text': int(dup_mask.sum()),
           'graph_coverage': float(cov.float().mean()),
           'resid_mean': R.mean(0).tolist(), 'resid_median': R.median(0).values.tolist(),
           'resid_sd': R.std(0).tolist(),
           'target_stats': {k: {'mean': v.mean(0).tolist(), 'sd': v.std(0).tolist()} for k, v in targets.items()},
           'raw_graph_corr': {d: float(np.corrcoef(targets['raw'][:, i].cpu(), targets['graph'][:, i].cpu())[0, 1]) for i, d in enumerate(DIMS)},
           'changed_frac': {d: float((targets['graph'][:, i] - targets['raw'][:, i]).abs().gt(0.01).float().mean()) for i, d in enumerate(DIMS)},
           'config': vars(a)}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(a.out, u_ids=u_ids,
             target_raw=targets['raw'].cpu().numpy().astype(np.float32),
             target_affine=targets['affine'].cpu().numpy().astype(np.float32),
             target_direct=targets['direct'].cpu().numpy().astype(np.float32),
             target_graph=targets['graph'].cpu().numpy().astype(np.float32),
             target_perm=targets['perm'].cpu().numpy().astype(np.float32),
             d_direct=torch.stack(directs).cpu().numpy().astype(np.float32),
             d_graph=torch.stack(graphs).cpu().numpy().astype(np.float32))
    a.out.with_suffix('.json').write_text(json.dumps(out, indent=2, default=str) + '\n')
    print(json.dumps(out, indent=1, default=str)[:1500])
    print('WROTE', a.out)


if __name__ == '__main__':
    main()
