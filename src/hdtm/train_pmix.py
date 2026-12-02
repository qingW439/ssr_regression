#!/usr/bin/env python3
"""P-Mix: budget-matched interleaved training.

Both schedules use exactly the same two streams:
  * a pure-unlabeled stream (417 batches, one pass, CE weight 1.0)
  * a joint stream (3200 steps: labelled CE + 0.25 * unlabeled CE)
front       : the 417 pure steps run first (exactly the P-CE pipeline), then the joint phase.
interleaved : the 417 pure steps are uniformly interleaved into the 3200 joint steps;
              the pure term uses an auxiliary histogram head (own parameters/optimizer state)
              so the main head only receives joint gradients.

Data access counts and per-stream order are identical in both schedules.
"""
import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

A = Path('/root/autodl-tmp/rankup_project') if 'SSR_ASSETS' not in __import__('os').environ else Path(__import__('os').environ['SSR_ASSETS'])
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'src/hdtm'))
sys.path.insert(0, str(REPO))
from hist_loss import HistHead, hist_loss, gaussian_target  # noqa: E402
from semilearn.datasets.nlp_datasets.emobank import GoldData, TextCollator, read_gold  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402
from train_hdt import HistVAD, metrics, param_groups, predict_texts  # noqa: E402


class UTexts(torch.utils.data.Dataset):
    def __init__(self, texts):
        self.texts = texts

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, i):
        return i, self.texts[i]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--fold', type=int, required=True)
    ap.add_argument('--out-dir', type=Path, required=True)
    ap.add_argument('--lambda-u', type=float, default=0.25)
    ap.add_argument('--pure-weight', type=float, default=1.0)
    ap.add_argument('--steps', type=int, default=3200)
    ap.add_argument('--pure-steps', type=int, default=417)
    ap.add_argument('--batch-size', type=int, default=16)
    ap.add_argument('--lr', type=float, default=1e-5)
    ap.add_argument('--weight-decay', type=float, default=5e-4)
    ap.add_argument('--layer-decay', type=float, default=0.75)
    ap.add_argument('--readout-steps', type=int, default=96)
    ap.add_argument('--readout-lr', type=float, default=5e-6)
    ap.add_argument('--readout-wd', type=float, default=0.01)
    ap.add_argument('--schedule', choices=('front', 'interleaved'), default='interleaved')
    ap.add_argument('--device', default='cuda')
    a = ap.parse_args()
    out = a.out_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    dev = torch.device(a.device)
    torch.manual_seed(1000 * a.seed + a.fold)

    z = np.load(A / f'm1_hdt_gate/fused/B_s{a.seed}_f{a.fold}.npz', allow_pickle=True)
    u_ids = np.load(A / 'm1_v2_assets/u_ids.npy', allow_pickle=True)
    assert list(z['u_ids']) == list(u_ids)
    q_val = torch.tensor(z['u_value'], device=dev)
    u_all = pd.read_parquet(A / 'data/emobank_processed/lb500_s0/train_ulb.parquet').set_index('id')
    utext = [u_all.at[i, 'text'] for i in u_ids]

    lb = read_gold(A / f'data/emobank_processed/lb500_s{a.seed}/train_lb.parquet', expected_n=500)
    man = json.loads((A / ('Semi-Supervised-Regression-avrrc/outputs/p0' if a.seed == 0
                           else f'Semi-Supervised-Regression-avrrc/outputs/p0_s{a.seed}') / 'fold_manifest.json').read_text())
    tr = lb[~lb['id'].isin(set(man['fold_ids'][str(a.fold)]))].reset_index(drop=True)
    ho = lb[lb['id'].isin(set(man['fold_ids'][str(a.fold)]))].reset_index(drop=True)
    tok = AutoTokenizer.from_pretrained(str(A / 'pretrained/roberta-base-uvr-clean'), local_files_only=True, use_fast=True)

    model = HistVAD().to(dev)
    aux = HistHead(model.encoder.config.hidden_size).to(dev)
    opt = torch.optim.AdamW(param_groups(model, a.lr, a.layer_decay) + [{'params': list(aux.parameters()), 'lr': a.lr}],
                            weight_decay=a.weight_decay)

    def collate(batch):
        idx = [i for i, _ in batch]
        return torch.tensor(idx), tok([s for _, s in batch], padding=True, truncation=True, max_length=128, return_tensors='pt')

    lb_dl = DataLoader(GoldData(tr), batch_size=a.batch_size, shuffle=True, collate_fn=TextCollator(tok, 128),
                       generator=torch.Generator().manual_seed(31_000 + 100 * a.seed + a.fold))
    pure_dl = DataLoader(UTexts(utext), batch_size=a.batch_size, shuffle=True, drop_last=False, collate_fn=collate,
                         generator=torch.Generator().manual_seed(19_000 + 100 * a.seed + a.fold))
    joint_dl = DataLoader(UTexts(utext), batch_size=a.batch_size, shuffle=True, collate_fn=collate,
                          generator=torch.Generator().manual_seed(19_000 + 100 * a.seed + a.fold))
    lb_it, pure_it, joint_it = iter(lb_dl), iter(pure_dl), iter(joint_dl)

    def next_lb():
        nonlocal lb_it
        try:
            return next(lb_it)
        except StopIteration:
            lb_it = iter(lb_dl)
            return next(lb_it)

    def next_from(it_name, dl):
        nonlocal pure_it, joint_it
        it = pure_it if it_name == 'pure' else joint_it
        try:
            v = next(it)
        except StopIteration:
            it = iter(dl)
            v = next(it)
        if it_name == 'pure':
            pure_it = it
        else:
            joint_it = it
        return v

    logs = []
    pure_seen = 0
    model.train()
    opt_pure = torch.optim.AdamW(list(model.encoder.parameters()) + list(aux.parameters()),
                                 lr=a.lr, weight_decay=a.weight_decay)
    sched = set()
    for k in range(1, a.pure_steps + 1):
        pos = int(round(k * a.steps / a.pure_steps))
        sched.add(min(max(pos, 1), a.steps))

    def pure_update():
        nonlocal pure_it
        pidx, pub = next_from('pure', pure_dl)
        pub = {k: v.to(dev) for k, v in pub.items()}
        states = model.encoder(**pub, return_dict=True).last_hidden_state
        m = pub['attention_mask'].unsqueeze(-1).to(states.dtype)
        pooled = (states * m).sum(1) / m.sum(1).clamp_min(1)
        ploss = a.pure_weight * hist_loss(aux(model.dropout(pooled)), q_val[pidx.to(dev)])
        opt_pure.zero_grad(set_to_none=True)
        ploss.backward()
        g = float(torch.nn.utils.clip_grad_norm_(list(model.encoder.parameters()) + list(aux.parameters()), 1.0))
        opt_pure.step()
        return float(ploss.detach()), g

    def joint_update(step):
        b, y, _ = next_lb()
        b = {k: v.to(dev) for k, v in b.items()}
        y = y.to(dev)
        idx, ub = next_from('joint', joint_dl)
        ub = {k: v.to(dev) for k, v in ub.items()}
        loss = hist_loss(model(**b), y) + a.lambda_u * hist_loss(model(**ub), q_val[idx.to(dev)])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        g = float(torch.nn.utils.clip_grad_norm_(list(model.parameters()), 1.0))
        opt.step()
        return float(loss.detach()), g

    if a.schedule == 'front':
        for _ in range(a.pure_steps):
            pure_update()
            pure_seen += 1
        for step in range(1, a.steps + 1):
            l, g = joint_update(step)
            if step % 400 == 0 or step == a.steps:
                logs.append({'step': step, 'joint_loss': l, 'pure_steps_seen': pure_seen, 'gnorm': g})
                print(json.dumps(logs[-1]), flush=True)
    else:
        for step in range(1, a.steps + 1):
            if step in sched:
                pl, pg = pure_update()
                pure_seen += 1
            else:
                pl, pg = 0.0, 0.0
            l, g = joint_update(step)
            if step % 400 == 0 or step == a.steps:
                logs.append({'step': step, 'joint_loss': l, 'pure_loss': pl, 'pure_steps_seen': pure_seen,
                             'gnorm': g})
                print(json.dumps(logs[-1]), flush=True)

    model.eval()
    base_ho = predict_texts(model, ho['text'].tolist(), tok, dev)
    torch.save({'model': model.state_dict(), 'aux': aux.state_dict()}, out / 'base.pth')

    ro = copy.deepcopy(model).to(dev)
    ro.train()
    opt2 = torch.optim.AdamW(ro.parameters(), lr=a.readout_lr, weight_decay=a.readout_wd)
    ro_dl = DataLoader(GoldData(tr), batch_size=a.batch_size, shuffle=True, collate_fn=TextCollator(tok, 128),
                       generator=torch.Generator().manual_seed(17_000 + a.fold))
    ro_it = iter(ro_dl)
    for _ in range(a.readout_steps):
        try:
            rb, ry, _ = next(ro_it)
        except StopIteration:
            ro_it = iter(ro_dl)
            rb, ry, _ = next(ro_it)
        rb = {k: v.to(dev) for k, v in rb.items()}
        ry = ry.to(dev)
        loss = hist_loss(ro(**rb), ry)
        opt2.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(ro.parameters(), 1.0)
        opt2.step()
    ro.eval()
    ro_ho = predict_texts(ro, ho['text'].tolist(), tok, dev)
    torch.save({'model': ro.state_dict()}, out / 'readout.pth')

    Y = ho[['V_norm', 'A_norm', 'D_norm']].to_numpy(np.float32)
    rep = {'arm': 'pmix', 'seed': a.seed, 'fold': a.fold, 'lam': a.lambda_u,
           'pure_weight': a.pure_weight, 'pure_steps': a.pure_steps, 'steps': a.steps,
           'base_metrics': metrics(Y, base_ho), 'metrics': metrics(Y, ro_ho),
           'train_log': logs,
           'config': {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(a).items()}}
    (out / 'result.json').write_text(json.dumps(rep, indent=2) + '\n')
    df = pd.DataFrame({'id': ho['id'], 'fold': a.fold})
    for i, d in enumerate(('V', 'A', 'D')):
        df[f'y_{d}'] = Y[:, i]
        df[f'base_{d}'] = base_ho[:, i]
        df[f'raw_{d}'] = ro_ho[:, i]
    df.to_parquet(out / 'oof_predictions.parquet', index=False)
    print(f'DONE pmix seed={a.seed} fold={a.fold} base={rep["base_metrics"]["mae"]:.6f} '
          f'readout={rep["metrics"]["mae"]:.6f}', flush=True)


if __name__ == '__main__':
    main()

