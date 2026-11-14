#!/usr/bin/env python3
"""Add the frozen 96-step supervised readout to a cross-fit unit and predict H_j/Q/U."""
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd, torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

ROOT = Path('/root/autodl-tmp/rankup_project')
sys.path.insert(0, str(ROOT/'Semi-Supervised-Regression-comp2'))
from semilearn.datasets.nlp_datasets.emobank import GoldData, TextCollator, read_gold  # noqa: E402
from scripts.vad_research.train_roberta_vad_supervised import RobertaVADRegressor  # noqa: E402

DATA = ROOT/'data/emobank_processed'; UVR = ROOT/'pretrained/roberta-base-simcse'; A = ROOT/'m1_v2_assets'


@torch.inference_mode()
def predict_texts(model, texts, tok, dev, bs=64):
    model.eval(); out = []
    for i in range(0, len(texts), bs):
        b = tok(list(texts[i:i+bs]), padding=True, truncation=True, max_length=128, return_tensors='pt')
        b = {k: v.to(dev) for k, v in b.items()}
        out.append(model(**b).float().cpu())
    return torch.cat(out).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--phase', choices=('A','B'), required=True)
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--fold', type=int, required=True)
    ap.add_argument('--j', type=int, required=True)
    ap.add_argument('--base', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--device', default='cuda')
    a = ap.parse_args()
    dev = torch.device(a.device)
    split = json.loads((A/'splits'/f'{a.phase}_s{a.seed}_f{a.fold}'/'split.json').read_text())
    hold = set(split['outer_holdout']) | set(split['query_ids']) | set(split['groups'][a.j]['hold_ids'])
    lb = read_gold(DATA/f'lb500_s{a.seed}/train_lb.parquet', expected_n=500)
    tr = lb[~lb['id'].isin(hold)].reset_index(drop=True)
    ho = lb[lb['id'].isin(split['groups'][a.j]['hold_ids'])].reset_index(drop=True)
    q_ids = set(split['query_ids'])
    q = lb[lb['id'].isin(q_ids)].reset_index(drop=True) if q_ids else ho.iloc[0:0]

    tok = AutoTokenizer.from_pretrained(str(UVR), local_files_only=True, use_fast=True)
    model = RobertaVADRegressor(str(UVR), dropout=0.1, offline=True).to(dev)
    ck = torch.load(a.base, map_location='cpu', weights_only=False)
    model.load_state_dict(ck['model'], strict=True); del ck
    model.eval()
    base_h = predict_texts(model, ho['text'].tolist(), tok, dev)
    # fixed 96-step supervised readout on the 240/300 cross-fit train rows
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=5e-6, weight_decay=0.01)
    dl = DataLoader(GoldData(tr), batch_size=16, shuffle=True, collate_fn=TextCollator(tok, 128),
                    generator=torch.Generator().manual_seed(17_000 + 100*a.seed + a.fold))
    it = iter(dl)
    for step in range(96):
        try: b, y, _ = next(it)
        except StopIteration:
            it = iter(dl); b, y, _ = next(it)
        b = {k: v.to(dev) for k, v in b.items()}; y = y.to(dev)
        loss = F.l1_loss(model(**b), y)
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
    model.eval()
    ho_pred = predict_texts(model, ho['text'].tolist(), tok, dev)
    q_pred = predict_texts(model, q['text'].tolist(), tok, dev) if len(q) else np.zeros((0,3), np.float32)
    u_ids = np.load(A/'u_ids.npy', allow_pickle=True)
    u = pd.read_parquet(DATA/'lb500_s0/train_ulb.parquet').set_index('id')
    u_texts = [u.at[i, 'text'] for i in u_ids]
    u_pred = predict_texts(model, u_texts, tok, dev)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(a.out, hold_ids=np.array(ho['id'].tolist(), dtype=object),
             hold_y=ho[['V_norm','A_norm','D_norm']].to_numpy(np.float32),
             hold_pred=ho_pred.astype(np.float32), base_hold_pred=base_h.astype(np.float32),
             query_ids=np.array(q['id'].tolist(), dtype=object),
             query_y=q[['V_norm','A_norm','D_norm']].to_numpy(np.float32) if len(q) else np.zeros((0,3),np.float32),
             query_pred=q_pred.astype(np.float32),
             u_ids=u_ids, u_pred=u_pred.astype(np.float32))
    resid = ho[['V_norm','A_norm','D_norm']].to_numpy(np.float32) - ho_pred
    print('DONE', a.out, 'hold_mae', float(np.abs(resid).mean()*4),
          'resid_sd', resid.std(0).round(4).tolist(), 'pred_sd', ho_pred.std(0).round(4).tolist())


if __name__ == '__main__':
    main()
