#!/usr/bin/env python3
"""Extract frozen UVR features for labeled (per seed) and the shared U pool."""
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd, torch
from transformers import AutoTokenizer

ROOT = Path('/root/autodl-tmp/rankup_project')
sys.path.insert(0, str(ROOT / 'Semi-Supervised-Regression-comp2'))
from scripts.vad_research.train_acvr import encode  # noqa: E402
from scripts.vad_research.train_roberta_vad_supervised import RobertaVADRegressor  # noqa: E402

DATA = ROOT / 'data/emobank_processed'
UVR = ROOT / 'pretrained/roberta-base-simcse'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, default=ROOT / 'm1_v2_assets')
    ap.add_argument('--device', default='cuda')
    a = ap.parse_args()
    out = a.out; out.mkdir(parents=True, exist_ok=True)
    dev = torch.device(a.device)
    tok = AutoTokenizer.from_pretrained(str(UVR), local_files_only=True, use_fast=True)
    enc = RobertaVADRegressor(str(UVR), dropout=0.1, offline=True).encoder.to(dev).eval()

    # U pool: intersection of the three unlabeled lists (frozen protocol)
    sets, texts = [], {}
    for s in (0, 1, 2):
        u = pd.read_parquet(DATA / f'lb500_s{s}' / 'train_ulb.parquet')
        sets.append(set(u['id'])); texts.update(dict(zip(u['id'], u['text'])))
    pool = sorted(set.intersection(*sets))
    np.save(out / 'u_ids.npy', np.array(pool, dtype=object), allow_pickle=True)
    u_texts = [texts[i] for i in pool]
    fu = encode(enc, u_texts, tok, dev).numpy().astype(np.float32)
    np.save(out / 'u_feat.npy', fu)
    print('U', fu.shape, 'unique texts', len(set(u_texts)), flush=True)

    for s in (0, 1, 2):
        lb = pd.read_parquet(DATA / f'lb500_s{s}' / 'train_lb.parquet')
        fl = encode(enc, lb['text'].tolist(), tok, dev).numpy().astype(np.float32)
        np.save(out / f'lb_s{s}_feat.npy', fl)
        print('LB', s, fl.shape, flush=True)
    (out / 'feature_manifest.json').write_text(json.dumps({
        'encoder': str(UVR), 'normalized': True, 'pooling': 'attention-mask mean',
        'u_count': len(pool), 'u_unique_texts': len(set(u_texts)),
        'label_counts': {s: 500 for s in (0, 1, 2)},
    }, indent=2) + '\n')


if __name__ == '__main__':
    main()
