#!/usr/bin/env python3
"""Probe a frozen P1_v2 readout on the candidate V edits."""
import argparse, json
from pathlib import Path
import numpy as np, pandas as pd, torch
from transformers import AutoTokenizer
import torch.nn.functional as F
import sys

ROOT = Path('/root/autodl-tmp/rankup_project')
sys.path.insert(0, str(ROOT/'Semi-Supervised-Regression-comp2'))
from scripts.vad_research.train_roberta_vad_supervised import RobertaVADRegressor  # noqa: E402
from semilearn.datasets.nlp_datasets.emobank import read_gold  # noqa: E402

DATA = ROOT/'data/emobank_processed'; UVR = ROOT/'pretrained/roberta-base-simcse'


@torch.inference_mode()
def predict(model, texts, tok, dev, bs=64):
    model.eval(); out = []
    for i in range(0, len(texts), bs):
        b = tok(list(texts[i:i+bs]), padding=True, truncation=True, max_length=128, return_tensors='pt')
        b = {k: v.to(dev) for k, v in b.items()}
        out.append(model(**b).float().cpu())
    return torch.cat(out).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', type=Path, required=True)
    ap.add_argument('--edits', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--margin-frac', type=float, default=0.1)
    ap.add_argument('--device', default='cuda')
    a = ap.parse_args()
    dev = torch.device(a.device)
    tok = AutoTokenizer.from_pretrained(str(UVR), local_files_only=True, use_fast=True)
    model = RobertaVADRegressor(str(UVR), dropout=0.1, offline=True).to(dev)
    ck = torch.load(a.ckpt, map_location='cpu', weights_only=False)
    model.load_state_dict(ck['model'] if 'model' in ck else ck, strict=True)
    del ck
    df = pd.read_csv(a.edits)
    po = predict(model, df.original.tolist(), tok, dev)
    pe = predict(model, df.edited.tolist(), tok, dev)
    # margin on the V_norm scale from the 320/80 pilot's labeled train fold
    lb = read_gold(DATA/'lb500_s0/train_lb.parquet', expected_n=500)
    man = json.loads((ROOT/'Semi-Supervised-Regression-avrrc/outputs/p0/fold_manifest.json').read_text())
    hold = set(man['fold_ids']['0'])
    outer = lb[~lb['id'].isin(hold)].reset_index(drop=True)
    rng = np.random.default_rng(20261111); y = outer['V_norm'].to_numpy()
    q = pd.qcut(y, 4, labels=False, duplicates='drop'); tr = []
    for k in np.unique(q):
        idx = np.where(q == k)[0]; rng.shuffle(idx); n_va = max(1, int(round(len(idx)*0.2)))
        tr.extend(idx[n_va:].tolist())
    vtr = y[tr]
    margin = float(a.margin_frac * (np.quantile(vtr, 0.75) - np.quantile(vtr, 0.25)))
    delta = pe[:, 0] - po[:, 0]
    d = df.direction.to_numpy()
    correct = (np.sign(delta) == np.sign(d)).astype(int)
    signed = d * delta
    hinge = np.maximum(0.0, margin - signed)
    df = df.assign(v_original=po[:, 0], v_edited=pe[:, 0], delta_v=delta,
                   signed_margin=signed, correct=correct, hinge=hinge)
    df.to_csv(a.out, index=False)
    def rep(g):
        return pd.Series({'n': len(g), 'dir_acc': float(g.correct.mean()),
                          'signed': float(g.signed_margin.mean()),
                          'hinge_rate': float((g.hinge > 0).mean()),
                          'abs_delta': float(g.delta_v.abs().mean())})
    by = df.groupby('edit_type').apply(rep).reset_index()
    overall = rep(df)
    print('margin_v_norm', round(margin, 6), 'margin_[1,5]', round(margin*4, 6))
    print('overall', overall.to_dict())
    print(by.to_string(index=False))
    (a.out.with_suffix('.json')).write_text(json.dumps(
        {'margin_v_norm': margin, 'margin_original': margin*4,
         'overall': overall.to_dict(), 'by_type': by.to_dict(orient='records')}, indent=2) + '\n')


if __name__ == '__main__':
    main()
