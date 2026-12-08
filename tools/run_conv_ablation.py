#!/usr/bin/env python3
"""6400-step staged convergence diagnostic for H-S / HDT-M / H-U.

Low-storage: stage readout runs on a temporary in-memory copy; only OOF/Dev
predictions, metrics, logs and a single latest_base.pth are retained.
This is a diagnostic entry, not part of the formal 1000 results.
"""
import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

A = Path('/root/autodl-tmp/rankup_project')
REPO = A / 'ssr_clean'
NS = A / 'm1_clean_final'
sys.path.insert(0, str(REPO / 'src'))
sys.path.insert(0, str(REPO / 'src/baselines'))
sys.path.insert(0, str(REPO / 'src/hdtm'))
import train_hist as TH  # noqa: E402
from budget_protocol import BudgetProtocol  # noqa: E402
from phase2_guard import target_path  # noqa: E402

DEV = A / 'data/emobank_processed/dev_gold.parquet'


def check(a):
    P = BudgetProtocol(1000, a.seed, a.fold)
    dev = pd.read_parquet(DEV)
    rec = {'model': a.model, 'seed': a.seed, 'fold': a.fold, 'dev_n': len(dev),
           'target': None, 'out': str(a.out), 'free_gib': None}
    if a.model == 'hdtm':
        p = P.fused_path()
        rec['target'] = str(p)
        rec['target_exists'] = p.is_file()
        z = np.load(p, allow_pickle=True)
        rec['target_budget'] = int(z['budget'])
    elif a.model == 'hu':
        p = target_path(P, 'point')
        rec['target'] = str(p)
        rec['target_exists'] = p.is_file()
        z = np.load(p, allow_pickle=True)
        rec['target_source'] = str(z['source'])
    rec['uvr'] = str(TH.UVR)
    rec['uvr_exists'] = TH.UVR.is_dir()
    rec['status'] = 'READY' if rec.get('target_exists', True) and rec['uvr_exists'] else 'MISSING'
    (a.out.parent).mkdir(parents=True, exist_ok=True)
    (a.out.parent / f'{a.model}_s{a.seed}_f{a.fold}_check.json').write_text(json.dumps(rec, indent=2))
    print(json.dumps(rec, indent=1))
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', choices=('hs', 'hdtm', 'hu'), required=True)
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--fold', type=int, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--steps', type=int, default=6400)
    ap.add_argument('--stages', type=int, nargs='+', default=[3200, 4800, 6400])
    ap.add_argument('--batch-size', type=int, default=16)
    ap.add_argument('--lr', type=float, default=1e-5)
    ap.add_argument('--weight-decay', type=float, default=5e-4)
    ap.add_argument('--layer-decay', type=float, default=0.75)
    ap.add_argument('--lambda-u', type=float, default=0.25)
    ap.add_argument('--readout-steps', type=int, default=96)
    ap.add_argument('--readout-lr', type=float, default=5e-6)
    ap.add_argument('--readout-wd', type=float, default=0.01)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--check', action='store_true')
    a = ap.parse_args()
    if a.check:
        check(a)
        return
    out = a.out.resolve()
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(out)
    out.mkdir(parents=True, exist_ok=True)
    dev_t = torch.device(a.device)
    TH.set_seed(1000 * a.seed + a.fold)
    P = BudgetProtocol(1000, a.seed, a.fold)
    tr, ho = P.student_unit()
    u_ids, u_texts = P.load_unlabeled()
    target = None
    if a.model == 'hdtm':
        z = np.load(P.fused_path(), allow_pickle=True)
        target = torch.tensor(z['u_value'], device=dev_t, dtype=torch.float32)
    elif a.model == 'hu':
        z = np.load(target_path(P, 'point'), allow_pickle=True)
        target = torch.tensor(z['target_raw'], device=dev_t, dtype=torch.float32)
    tok = AutoTokenizer.from_pretrained(str(TH.UVR), local_files_only=True, use_fast=True)
    model = TH.HistVAD().to(dev_t)
    opt = torch.optim.AdamW(TH.param_groups(model, a.lr, a.layer_decay), weight_decay=a.weight_decay)
    lb_dl = DataLoader(TH.GoldData(tr), batch_size=a.batch_size, shuffle=True,
                       collate_fn=TH.TextCollator(tok, 128),
                       generator=torch.Generator().manual_seed(31_000 + 100 * a.seed + a.fold))
    lb_it = iter(lb_dl)

    def collate(batch):
        idx = [i for i, _ in batch]
        t = tok([s for _, s in batch], padding=True, truncation=True, max_length=128, return_tensors='pt')
        return torch.tensor(idx), t

    if target is not None:
        u_dl = DataLoader(TH.UTexts(u_texts), batch_size=a.batch_size, shuffle=True, collate_fn=collate,
                          generator=torch.Generator().manual_seed(19_000 + 100 * a.seed + a.fold))
        u_it = iter(u_dl)
    dev = pd.read_parquet(DEV)
    dev_texts = dev['text'].tolist()
    hist = []
    stage_rows = []
    acc_s, acc_u, acc_g, n_acc = 0.0, 0.0, 0.0, 0
    for step in range(a.steps):
        model.train()
        try:
            b, y, _ = next(lb_it)
        except StopIteration:
            lb_it = iter(lb_dl)
            b, y, _ = next(lb_it)
        b = {k: v.to(dev_t) for k, v in b.items()}
        y = y.to(dev_t)
        logits = model(**b)
        ce_s = TH.hist_loss(logits, y)
        loss = ce_s
        ce_u_val = 0.0
        if target is not None:
            try:
                idx, ub = next(u_it)
            except StopIteration:
                u_it = iter(u_dl)
                idx, ub = next(u_it)
            ub = {k: v.to(dev_t) for k, v in ub.items()}
            ce_u = TH.hist_loss(model(**ub), target[idx.to(dev_t)])
            loss = ce_s + a.lambda_u * ce_u
            ce_u_val = float(ce_u.detach())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
        opt.step()
        acc_s += float(ce_s.detach()); acc_u += ce_u_val; acc_g += gnorm; n_acc += 1
        if (step + 1) % 400 == 0:
            rec = {'step': step + 1, 'ce_s_mean': acc_s / n_acc, 'ce_u_mean': acc_u / n_acc,
                   'gnorm_mean': acc_g / n_acc}
            hist.append(rec)
            print(json.dumps(rec), flush=True)
            acc_s = acc_u = acc_g = 0.0; n_acc = 0
        if (step + 1) in a.stages:
            st = step + 1
            model.eval()
            base = TH.predict(model, ho['text'].tolist(), tok, dev_t, decode='corrected')
            base_df = pd.DataFrame({'id': ho['id'].astype(str), 'y_V': ho['V_norm'], 'y_A': ho['A_norm'],
                                    'y_D': ho['D_norm'], 'p_V': base[:, 0], 'p_A': base[:, 1], 'p_D': base[:, 2]})
            base_mac = TH.metrics(base_df[['y_V', 'y_A', 'y_D']].to_numpy(float),
                                  base_df[['p_V', 'p_A', 'p_D']].to_numpy(float))
            dev_base = TH.predict(model, dev_texts, tok, dev_t, decode='corrected')
            ro = copy.deepcopy(model).to(dev_t)
            ro.train()
            opt2 = torch.optim.AdamW(ro.parameters(), lr=a.readout_lr, weight_decay=a.readout_wd)
            ro_dl = DataLoader(TH.GoldData(tr), batch_size=a.batch_size, shuffle=True,
                               collate_fn=TH.TextCollator(tok, 128),
                               generator=torch.Generator().manual_seed(17_000 + a.fold))
            ro_it = iter(ro_dl)
            for _ in range(a.readout_steps):
                try:
                    rb, ry, _ = next(ro_it)
                except StopIteration:
                    ro_it = iter(ro_dl)
                    rb, ry, _ = next(ro_it)
                rb = {k: v.to(dev_t) for k, v in rb.items()}
                loss_r = TH.hist_loss(ro(**rb), ry.to(dev_t))
                opt2.zero_grad(set_to_none=True)
                loss_r.backward()
                torch.nn.utils.clip_grad_norm_(ro.parameters(), 1.0)
                opt2.step()
            ro.eval()
            rd = TH.predict(ro, ho['text'].tolist(), tok, dev_t, decode='corrected')
            dev_rd = TH.predict(ro, dev_texts, tok, dev_t, decode='corrected')
            ro_df = pd.DataFrame({'id': ho['id'].astype(str), 'y_V': ho['V_norm'], 'y_A': ho['A_norm'],
                                  'y_D': ho['D_norm'], 'p_V': rd[:, 0], 'p_A': rd[:, 1], 'p_D': rd[:, 2]})
            ro_mac = TH.metrics(ro_df[['y_V', 'y_A', 'y_D']].to_numpy(float),
                                ro_df[['p_V', 'p_A', 'p_D']].to_numpy(float))
            base_df.to_parquet(out / f'stage{st}_base_oof.parquet', index=False)
            ro_df.to_parquet(out / f'stage{st}_readout_oof.parquet', index=False)
            pd.DataFrame({'id': dev['id'], 'p_V': dev_base[:, 0], 'p_A': dev_base[:, 1], 'p_D': dev_base[:, 2]}).to_parquet(
                out / f'stage{st}_base_dev.parquet', index=False)
            pd.DataFrame({'id': dev['id'], 'p_V': dev_rd[:, 0], 'p_A': dev_rd[:, 1], 'p_D': dev_rd[:, 2]}).to_parquet(
                out / f'stage{st}_readout_dev.parquet', index=False)
            rec = {'step': st, 'base': base_mac, 'readout': ro_mac,
                   'readout_delta_mae': ro_mac['mae'] - base_mac['mae']}
            (out / f'stage{st}_metrics.json').write_text(json.dumps(rec, indent=2))
            torch.save({'model': model.state_dict(), 'step': st, 'seed': a.seed, 'fold': a.fold,
                        'model_name': a.model}, out / 'latest_base.pth')
            stage_rows.append(rec)
            del ro, opt2, ro_dl, ro_it
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            print('STAGE', json.dumps(rec), flush=True)
            model.train()
    pd.DataFrame(hist).to_csv(out / 'interval_train_stats.csv', index=False)
    meta = {'model': a.model, 'seed': a.seed, 'fold': a.fold, 'steps': a.steps, 'stages': a.stages,
            'target': str(a.model), 'config': {k: getattr(a, k) for k in
            ('batch_size', 'lr', 'weight_decay', 'layer_decay', 'lambda_u', 'readout_steps', 'readout_lr', 'readout_wd')},
            'stage_metrics': stage_rows}
    (out / 'run_meta.json').write_text(json.dumps(meta, indent=2))
    print('DONE', out)


if __name__ == '__main__':
    main()
