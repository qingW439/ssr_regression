#!/usr/bin/env python3
"""Replay P2_v2 unlabeled ARC on held-out labeled pairs (seed0 fold0, 320/80)."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd, torch
import torch.nn.functional as F
from transformers import AutoTokenizer

ROOT = Path('/root/autodl-tmp/rankup_project')
sys.path.insert(0, str(ROOT/'Semi-Supervised-Regression-comp2'))
from scripts.vad_research.train_roberta_vad_supervised import RobertaVADRegressor  # noqa: E402
from semilearn.datasets.nlp_datasets.emobank import GoldData, TextCollator, read_gold  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

DATA = ROOT/'data/emobank_processed'; UVR = ROOT/'pretrained/roberta-base-simcse'; AV = ROOT/'Semi-Supervised-Regression-avrrc/outputs'
DIMS = ('V','A','D')


def split_320_80(y, seed=20261111):
    rng = np.random.default_rng(seed); q = pd.qcut(y[:,0], 4, labels=False, duplicates='drop')
    tr, va = [], []
    for k in np.unique(q):
        idx = np.where(q == k)[0]; rng.shuffle(idx); n_va = max(1, int(round(len(idx)*0.2)))
        va.extend(idx[:n_va].tolist()); tr.extend(idx[n_va:].tolist())
    while len(va) > 80: tr.append(va.pop())
    while len(va) < 80: va.append(tr.pop())
    return np.array(tr), np.array(va)


@torch.inference_mode()
def enc_feat(model, texts, tok, dev):
    model.eval(); out = []
    for i in range(0, len(texts), 64):
        b = tok(list(texts[i:i+64]), padding=True, truncation=True, max_length=128, return_tensors='pt')
        b = {k: v.to(dev) for k, v in b.items()}
        st = model.encoder(**b, return_dict=True).last_hidden_state
        m = b['attention_mask'].unsqueeze(-1).float()
        out.append(((st*m).sum(1)/m.sum(1).clamp_min(1)).cpu())
    return torch.cat(out)


@torch.inference_mode()
def pred(model, texts, tok, dev):
    model.eval(); out = []
    for i in range(0, len(texts), 64):
        b = tok(list(texts[i:i+64]), padding=True, truncation=True, max_length=128, return_tensors='pt')
        b = {k: v.to(dev) for k, v in b.items()}
        out.append(model(**b).float().cpu())
    return torch.cat(out).numpy()


def load(ckpt, dev, with_arc=False):
    m = RobertaVADRegressor(str(UVR), dropout=0.1, offline=True).to(dev)
    ck = torch.load(ckpt, map_location='cpu', weights_only=False)
    m.load_state_dict(ck['model'], strict=True)
    arc = None
    if with_arc:
        arc = torch.nn.Linear(768, 6).to(dev)
        arc.load_state_dict(ck['arc'], strict=True)
    return m, arc


def main():
    dev = torch.device('cuda')
    tok = AutoTokenizer.from_pretrained(str(UVR), local_files_only=True, use_fast=True)
    lb = read_gold(DATA/'lb500_s0/train_lb.parquet', expected_n=500)
    man = json.loads((AV/'p0/fold_manifest.json').read_text()); hold = set(man['fold_ids']['0'])
    outer = lb[~lb['id'].isin(hold)].reset_index(drop=True)
    itr, iva = split_320_80(outer[['V_norm','A_norm','D_norm']].to_numpy())
    val = outer.iloc[iva].reset_index(drop=True)
    Y = val[['V_norm','A_norm','D_norm']].to_numpy(np.float64)
    texts = val['text'].tolist()

    p2, arc = load(ROOT/'causal_v2_retrain/seed0_P2_fold0/base.pth', dev, with_arc=True)
    p1_ro, _ = load(ROOT/'causal_v2_retrain/seed0_P1_fold0/readout.pth', dev)
    p2_ro, _ = load(ROOT/'causal_v2_retrain/seed0_P2_fold0/readout.pth', dev)
    feat = enc_feat(p2, texts, tok, dev).to(dev)
    with torch.no_grad():
        logits = arc(feat).view(-1, 3, 2)
    score = (logits[..., 0] - logits[..., 1]).cpu().numpy()
    P1 = pred(p1_ro, texts, tok, dev); P2 = pred(p2_ro, texts, tok, dev)

    rows = []
    for di, d in enumerate(DIMS):
        y = Y[:, di]; s = score[:, di]; a = P1[:, di]; b = P2[:, di]
        td = y[:, None] - y[None, :]
        sd = s[:, None] - s[None, :]
        diff = np.stack([sd, -sd], -1) / 0.5
        conf = np.exp(diff - diff.max(-1, keepdims=True)); conf = conf / conf.sum(-1, keepdims=True)
        conf = conf.max(-1)
        pseudo = np.where(sd > 0, 1, -1)
        true = np.sign(td)
        iu = np.triu_indices(len(y), 1)
        tdw = td[iu]; tw = true[iu]; pw = pseudo[iu]; cw = conf[iu]
        valid = tw != 0
        tdw, tw, pw, cw = tdw[valid], tw[valid], pw[valid], cw[valid]
        sel = cw >= 0.95
        correct = pw == tw
        rd1 = (a[:, None] - a[None, :])[iu][valid]
        rd2 = (b[:, None] - b[None, :])[iu][valid]
        for k in range(len(tw)):
            rows.append({'dim': d, 'true_diff': float(abs(tdw[k])), 'conf': cw[k], 'selected': bool(sel[k]),
                         'arc_correct': bool(correct[k]), 'reg1_correct': bool(np.sign(rd1[k]) == tw[k]),
                         'reg2_correct': bool(np.sign(rd2[k]) == tw[k])})
    df = pd.DataFrame(rows)
    df['bin'] = pd.cut(df.true_diff, bins=[0, 0.05, 0.1, 0.2, 1.0], include_lowest=True).astype(str)

    def agg(g):
        s = g[g.selected]
        return pd.Series({'n': len(g), 'sel_n': len(s),
                          'arc_acc_all': float(g.arc_correct.mean()),
                          'arc_acc_sel': float(s.arc_correct.mean()) if len(s) else np.nan,
                          'hc_err': float((~s.arc_correct).mean()) if len(s) else np.nan,
                          'reg1_acc': float(g.reg1_correct.mean()),
                          'reg2_acc': float(g.reg2_correct.mean())})
    by_dim = df.groupby('dim').apply(agg, include_groups=False).reset_index()
    by_bin = df.groupby(['dim','bin'], observed=True).apply(agg, include_groups=False).reset_index()
    overall = agg(df)
    # per-dim MAE on the 80
    mae = {d: {'P1': float(np.abs(P1[:,i]-Y[:,i]).mean()*4), 'P2': float(np.abs(P2[:,i]-Y[:,i]).mean()*4)} for i, d in enumerate(DIMS)}
    print('overall', overall.to_dict())
    print(by_dim.to_string(index=False))
    print('MAE80', mae)
    print('arc_acc_sel by bin')
    print(by_bin.to_string(index=False))
    out = {'overall': overall.to_dict(), 'by_dim': by_dim.to_dict(orient='records'),
           'by_bin': by_bin.to_dict(orient='records'), 'mae80': mae,
           'n_val': len(val), 'margin_cutoff': 0.95}
    (ROOT/'m1_v2_assets/arc_diag_s0_f0.json').write_text(json.dumps(out, indent=2, default=str) + '\n')
    df.to_csv(ROOT/'m1_v2_assets/arc_pairs_s0_f0.csv', index=False)
    print('WROTE arc_diag_s0_f0.json')


if __name__ == '__main__':
    main()
