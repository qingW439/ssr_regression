#!/usr/bin/env python3
"""RESEARCH_0009 ORDRANK bounded GPU pilot: one seed0/fold0 arm.

ORDRANK uses the frozen, label-free zero-shot MLM VAD scores from RESEARCH_0007
as a *pairwise ordering* signal on the 6657 unlabeled EmoBank training
sentences.  It adds a dimension-weighted pairwise logistic ranking loss on the
regression-head outputs to the matched 96-step supervised L1 readout from the
frozen UVR-SimCSE base.  Only the sign of weak-score differences is used; no
absolute weak level is imposed.

Arms:
  ctrl : lambda_u = 0, but the same dummy unlabeled forward and rank-loss
         computation are executed so dropout RNG and compute match
  ord  : dimension-weighted pairwise rank loss, lambda calibrated at step 0
         to 2% of the supervised gradient norm
  shuf : identical weak-score matrix with rows permuted across unlabeled
         sentences (negative control), independently calibrated to 2%

No DEV/TEST access.  Holdout labels are used only to write OOF predictions and
compute metrics after training.  Holdout text is not in the unlabeled corpus.
No model checkpoint is written (disk budget).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer

ROOT = Path('/root/autodl-tmp/rankup_project')
REPO = ROOT / 'Semi-Supervised-Regression-comp2'
WORK = ROOT / 'Semi-Supervised-Regression-ordrank'
sys.path.insert(0, str(REPO))
from semilearn.datasets.nlp_datasets.emobank import NORM_COLUMNS, read_gold  # noqa: E402
from scripts.vad_research.train_roberta_vad_supervised import (  # noqa: E402
    RobertaVADRegressor, set_seed,
)
from scripts.vad_research.train_acvr import (  # noqa: E402
    encode, knn_calibrate, predict_texts,
)
from scripts.emobank.train_emobank_supervised import metric_report  # noqa: E402

DIMS = ('V', 'A', 'D')
PREREG = WORK / 'docs/M1_ORDRANK_PREREG_20261105.md'
WEAK = ROOT / 'Semi-Supervised-Regression-zsl/outputs/zsl/weak_scores.parquet'
GATE0 = WORK / 'outputs/ordrank/ordrank_gate0.json'


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


class TextData(Dataset):
    def __init__(self, ids, texts, y):
        self.ids, self.texts = list(ids), list(texts)
        self.y = np.asarray(y, np.float32)

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        return self.texts[i], self.y[i], self.ids[i]


class WeakData(Dataset):
    def __init__(self, ids, texts, target):
        self.ids, self.texts = list(ids), list(texts)
        self.target = np.asarray(target, np.float32)

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        return self.texts[i], self.target[i], self.ids[i]


def collate_text(tok, max_len=128):
    def f(batch):
        texts = [x[0] for x in batch]
        y = torch.tensor(np.stack([x[1] for x in batch]), dtype=torch.float32)
        ids = [x[2] for x in batch]
        enc = tok(texts, padding=True, truncation=True, max_length=max_len,
                  return_tensors='pt')
        return enc, y, ids
    return f


def forever(loader):
    while True:
        for batch in loader:
            yield batch


def build_corpus(data_root: Path):
    sets, texts = [], {}
    for s in (0, 1, 2):
        u = pd.read_parquet(data_root / f'lb500_s{s}' / 'train_ulb.parquet')
        sets.append(set(u['id'].astype(str)))
        for i, t in zip(u['id'], u['text']):
            texts.setdefault(str(i), str(t))
    corpus_ids = sorted(set.intersection(*sets))
    corpus_sha = hashlib.sha256('\n'.join(corpus_ids).encode()).hexdigest()
    return corpus_ids, [texts[i] for i in corpus_ids], corpus_sha


def pairwise_rank_loss(pred, weak, dims, weights, tau, top_frac):
    """Dimension-weighted pairwise logistic ranking loss (pure order)."""
    b = pred.shape[0]
    eye = torch.eye(b, dtype=torch.bool, device=pred.device)
    total, wsum = pred.sum() * 0.0, 0.0
    for j, d in enumerate(DIMS):
        if d not in dims:
            continue
        s = weak[:, j]
        p = pred[:, j]
        ds = s[:, None] - s[None, :]
        dp = p[:, None] - p[None, :]
        mask = (~eye) & (ds.abs() > 1e-9)
        if mask.sum() == 0:
            continue
        ad = ds.abs()[mask]
        thr = torch.quantile(ad, 1.0 - top_frac)
        sel = mask & (ds.abs() >= thr)
        if sel.sum() == 0:
            continue
        loss = F.softplus(-torch.sign(ds[sel]) * dp[sel] / tau).mean()
        w = float(weights[d])
        total = total + w * loss
        wsum += w
    if wsum == 0.0:
        return pred.sum() * 0.0
    return total / wsum


def grad_norm(loss, params):
    for p in params:
        if p.grad is not None:
            p.grad = None
    loss.backward()
    total = 0.0
    for p in params:
        if p.grad is not None:
            total += float(p.grad.detach().pow(2).sum())
    return float(np.sqrt(total))


def metrics(y, p):
    m = metric_report(y, p)
    return {
        'macro_mae': float(m['macro_mae_original_scale']),
        'macro_pearson': float(np.mean([m[d]['pearson'] for d in DIMS])),
        'macro_ccc': float(np.mean([m[d]['ccc'] for d in DIMS])),
        'macro_r2': float(np.mean([m[d]['r2'] for d in DIMS])),
        'per_dim': {d: {k: float(m[d][k]) for k in ('mae', 'pearson', 'ccc', 'r2')}
                    for d in DIMS},
        'pred_std': {d: float(p[:, i].std()) for i, d in enumerate(DIMS)},
        'true_std': {d: float(y[:, i].std()) for i, d in enumerate(DIMS)},
        'sd_ratio': {d: float(p[:, i].std() / max(y[:, i].std(), 1e-12))
                     for i, d in enumerate(DIMS)},
        'mean_bias': {d: float((p[:, i] - y[:, i]).mean()) for i, d in enumerate(DIMS)},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--fold', type=int, default=0)
    ap.add_argument('--manifest', type=Path,
                    default=REPO / 'outputs/p0/fold_manifest.json')
    ap.add_argument('--data-seed', type=int, default=0, choices=(0, 1, 2))
    ap.add_argument('--data-root', type=Path,
                    default=ROOT / 'data/emobank_processed')
    ap.add_argument('--pretrain-path', type=Path,
                    default=ROOT / 'pretrained/roberta-base-simcse')
    ap.add_argument('--base-ckpt', type=Path,
                    default=REPO / 'outputs/simcse_e0/seed0_fold0/base.pth')
    ap.add_argument('--weak-scores', type=Path, default=WEAK)
    ap.add_argument('--gate0', type=Path, default=GATE0)
    ap.add_argument('--out-dir', type=Path, required=True)
    ap.add_argument('--arm', choices=('ctrl', 'ord', 'shuf'), required=True)
    ap.add_argument('--steps', type=int, default=96)
    ap.add_argument('--batch-size', type=int, default=16)
    ap.add_argument('--lr', type=float, default=5e-6)
    ap.add_argument('--weight-decay', type=float, default=0.01)
    ap.add_argument('--clip-grad-norm', type=float, default=1.0)
    ap.add_argument('--max-length', type=int, default=128)
    ap.add_argument('--lambda-ratio', type=float, default=0.02)
    ap.add_argument('--shuffle-seed', type=int, default=20261105)
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--device', default='cuda')
    a = ap.parse_args()
    if a.smoke:
        a.steps = 2
    if a.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but not available')
    dev = torch.device(a.device if torch.cuda.is_available() else 'cpu')
    out = a.out_dir.resolve()
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f'Refusing to overwrite nonempty output: {out}')
    out.mkdir(parents=True, exist_ok=True)

    gate0 = json.loads(a.gate0.read_text())
    if not gate0.get('gate0_pass'):
        raise RuntimeError('Gate 0 did not pass; refusing to train')
    active = list(gate0['active_dims'])
    weights = {d: float(gate0['dim_weights'][d]) for d in active}
    tau = float(gate0['tau'])
    top_frac = float(gate0['top_pair_fraction'])
    print(f'[gate0] active={active} weights={weights} tau={tau} '
          f'top_frac={top_frac}', flush=True)

    # --- fold data ---
    split_dir = a.data_root / f'lb500_s{a.data_seed}'
    lb = read_gold(split_dir / 'train_lb.parquet', expected_n=500)
    lb['id'] = lb['id'].astype(str)
    man = json.loads(a.manifest.read_text())
    hold_ids = [str(i) for i in man['fold_ids'][str(a.fold)]]
    hold_set = set(hold_ids)
    train_ids = [str(i) for i in lb['id'] if str(i) not in hold_set]
    if len(hold_ids) != 100 or len(train_ids) != 400:
        raise ValueError('bad fold sizes')
    if set(train_ids) & hold_set:
        raise ValueError('held-out ids leaked into training ids')
    lb_train = lb[lb['id'].isin(train_ids)].reset_index(drop=True)
    lb_hold = lb[lb['id'].isin(hold_ids)].reset_index(drop=True)
    if len(lb_train) != 400 or len(lb_hold) != 100:
        raise ValueError('label frames do not match fold')
    y_train = lb_train.loc[:, list(NORM_COLUMNS)].to_numpy(np.float32)
    y_hold = lb_hold.loc[:, list(NORM_COLUMNS)].to_numpy(np.float32)

    # --- unlabeled corpus + frozen zero-shot scores ---
    corpus_ids, corpus_texts, corpus_sha = build_corpus(a.data_root)
    if set(corpus_ids) & hold_set:
        raise RuntimeError('holdout ids in unlabeled corpus')
    ws = pd.read_parquet(a.weak_scores)
    assert set(ws['split']) <= {'ulb', 'train'}
    wu = ws[ws['split'] == 'ulb'].set_index('id')
    wt = ws[ws['split'] == 'train'].set_index('id')
    missing = [i for i in corpus_ids if i not in wu.index]
    if missing:
        raise RuntimeError(f'{len(missing)} corpus ids missing weak scores')
    w_ulb = wu.loc[corpus_ids, ['w_V', 'w_A', 'w_D']].to_numpy(np.float64)
    w_tr = wt.loc[lb_train['id'].tolist(), ['w_V', 'w_A', 'w_D']].to_numpy(np.float64)
    assert len(w_tr) == 400

    if a.arm == 'shuf':
        perm = np.random.default_rng(a.shuffle_seed).permutation(len(corpus_ids))
        target_arm = w_ulb[perm]
    else:
        target_arm = w_ulb
    print(f'[data] train={len(lb_train)} hold={len(lb_hold)} corpus={len(corpus_ids)} '
          f'corpus_sha={corpus_sha[:16]} arm={a.arm}', flush=True)
    print(f'[weak] target_ulb mean={target_arm.mean(0).round(4).tolist()} '
          f'std={target_arm.std(0).round(4).tolist()}', flush=True)

    # --- model / tokenizer ---
    tok = AutoTokenizer.from_pretrained(str(a.pretrain_path),
                                        local_files_only=True, use_fast=True)
    model = RobertaVADRegressor(str(a.pretrain_path), dropout=0.1,
                                offline=True).to(dev)
    ck = torch.load(a.base_ckpt, map_location='cpu', weights_only=False)
    model.load_state_dict(ck['model'], strict=True)
    print(f'[base] loaded {a.base_ckpt} steps={ck.get("steps")} lr={ck.get("lr")}',
          flush=True)
    params = [p for p in model.parameters() if p.requires_grad]

    # --- step-0 lambda calibration on fixed batches (matched across arms) ---
    cal_l = lb_train.sample(n=min(16, len(lb_train)), random_state=9901)
    rng = np.random.default_rng(7702)
    cal_u = rng.choice(len(corpus_texts), size=min(16, len(corpus_texts)), replace=False)
    bcl = {k: v.to(dev) for k, v in tok(cal_l['text'].astype(str).tolist(),
                                        padding=True, truncation=True,
                                        max_length=a.max_length,
                                        return_tensors='pt').items()}
    ycl = torch.tensor(cal_l.loc[:, list(NORM_COLUMNS)].to_numpy(np.float32), device=dev)
    bcu = {k: v.to(dev) for k, v in tok([corpus_texts[i] for i in cal_u],
                                        padding=True, truncation=True,
                                        max_length=a.max_length,
                                        return_tensors='pt').items()}
    tcu = torch.tensor(target_arm[cal_u], dtype=torch.float32, device=dev)
    model.train()
    set_seed(777)
    g_sup = grad_norm(F.l1_loss(model(**bcl), ycl), params)
    set_seed(777)
    g_aux = grad_norm(pairwise_rank_loss(model(**bcu), tcu, active, weights,
                                         tau, top_frac), params)
    ratio = float(g_aux / max(g_sup, 1e-12))
    lam = 0.0 if a.arm == 'ctrl' else float(
        np.clip(a.lambda_ratio / max(ratio, 1e-12), 1e-4, 1e4))
    print(f'[calib] g_sup={g_sup:.4f} g_aux={g_aux:.6f} ratio={ratio:.6f} '
          f'lambda={lam:.6f}', flush=True)

    # --- training ---
    ds_l = TextData(lb_train['id'].tolist(), lb_train['text'].astype(str).tolist(), y_train)
    ds_u = WeakData(corpus_ids, corpus_texts, target_arm)
    dl_l = DataLoader(ds_l, batch_size=a.batch_size, shuffle=True,
                      collate_fn=collate_text(tok, a.max_length),
                      generator=torch.Generator().manual_seed(17_000 + a.fold))
    dl_u = DataLoader(ds_u, batch_size=a.batch_size, shuffle=True,
                      collate_fn=collate_text(tok, a.max_length),
                      generator=torch.Generator().manual_seed(31_000 + a.fold))
    it_l, it_u = forever(dl_l), forever(dl_u)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    set_seed(2_000 + a.fold)  # identical dropout/data order for every arm
    logs = []
    for step in range(a.steps):
        b, y, _ = next(it_l)
        bu, tu_b, _ = next(it_u)
        b = {k: v.to(dev) for k, v in b.items()}
        bu = {k: v.to(dev) for k, v in bu.items()}
        y = y.to(dev)
        tu_b = tu_b.to(dev)
        model.train()
        pred = model(**b)
        sup = F.l1_loss(pred, y)
        pu = model(**bu)
        aux = pairwise_rank_loss(pu, tu_b, active, weights, tau, top_frac)
        loss = sup + lam * aux
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if a.clip_grad_norm > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), a.clip_grad_norm)
        opt.step()
        rec = {'step': step + 1, 'sup_l1': float(sup.detach()),
               'aux_rank': float(aux.detach()), 'lam': lam,
               'total': float(loss.detach())}
        logs.append(rec)
        if (step + 1) % 16 == 0 or step == 0:
            print(f"[sup] {step + 1}/{a.steps} L1={rec['sup_l1']:.6f} "
                  f"aux={rec['aux_rank']:.6f} total={rec['total']:.6f}", flush=True)

    # --- evaluation: Student Raw + existing VRR post-processing ---
    model.eval()
    hs = TextData(lb_hold['id'].tolist(), lb_hold['text'].astype(str).tolist(), y_hold)
    hdl = DataLoader(hs, batch_size=32, shuffle=False,
                     collate_fn=collate_text(tok, a.max_length))
    raw_h, ids_h = [], []
    with torch.inference_mode():
        for b, y, bid in hdl:
            b = {k: v.to(dev) for k, v in b.items()}
            raw_h.append(model(**b).float().cpu())
            ids_h.extend(bid)
    raw_h = torch.cat(raw_h).numpy()

    l_feat = encode(model.encoder, lb_train['text'].astype(str).tolist(), tok, dev).to(dev)
    hold_feat = encode(model.encoder, lb_hold['text'].astype(str).tolist(), tok, dev).to(dev)
    ulb = pd.read_parquet(split_dir / 'train_ulb.parquet')
    raw_ulb = predict_texts(model, ulb['text'].astype(str).tolist(), tok, dev, bs=64)
    mu_ulb = raw_ulb.mean(0).to(dev)
    q = knn_calibrate(torch.tensor(raw_h, device=dev), hold_feat, l_feat,
                      torch.tensor(y_train, device=dev), 20, 0.1, 0.4, 0.3)
    q = mu_ulb + (q - mu_ulb) * 1.2
    vrr_h = q.cpu().numpy()

    df = pd.DataFrame({'id': ids_h, 'fold': a.fold})
    for j, d in enumerate(DIMS):
        df[f'y_{d}'] = y_hold[:, j]
        df[f'raw_{d}'] = raw_h[:, j]
        df[f'vrr_{d}'] = vrr_h[:, j]
    df.to_parquet(out / 'oof_predictions.parquet', index=False)

    res = {
        'candidate': 'ORDRANK (Zero-shot Ordinal Rank Distillation)',
        'arm': a.arm,
        'fold': a.fold,
        'data_seed': a.data_seed,
        'n': int(len(df)),
        'n_train': int(len(lb_train)),
        'n_holdout': int(len(lb_hold)),
        'raw': metrics(y_hold, raw_h),
        'vrr': metrics(y_hold, vrr_h),
        'grad_sup': g_sup,
        'grad_aux_lambda1': g_aux,
        'grad_ratio': ratio,
        'lambda': lam,
        'lambda_ratio_target': a.lambda_ratio,
        'active_dims': active,
        'dim_weights': weights,
        'tau': tau,
        'top_pair_fraction': top_frac,
        'sup_loss_first': logs[0]['sup_l1'] if logs else None,
        'sup_loss_last': logs[-1]['sup_l1'] if logs else None,
        'aux_loss_first': logs[0]['aux_rank'] if logs else None,
        'aux_loss_last': logs[-1]['aux_rank'] if logs else None,
        'target_ulb_mean': target_arm.mean(0).tolist(),
        'target_ulb_std': target_arm.std(0).tolist(),
        'shuffle_seed': a.shuffle_seed if a.arm == 'shuf' else None,
        'corpus_n': len(corpus_ids),
        'corpus_sha256': corpus_sha,
        'weak_scores': str(a.weak_scores),
        'weak_scores_sha256': sha256_file(a.weak_scores),
        'gate0_json': str(a.gate0),
        'gate0_json_sha256': sha256_file(a.gate0),
        'base_ckpt': str(a.base_ckpt),
        'base_ckpt_sha256': sha256_file(a.base_ckpt),
        'script_sha256': sha256_file(Path(__file__)),
        'prereg_sha256': sha256_file(PREREG),
        'holdout_in_corpus': False,
        'holdout_labels_used_in_training': False,
        'dev_read': False,
        'test_read': False,
        'smoke': bool(a.smoke),
        'checkpoint_saved': False,
    }
    (out / 'ordrank_metrics.json').write_text(json.dumps(res, indent=2) + '\n')
    (out / 'run_config.json').write_text(json.dumps({
        **vars(a), 'device': str(dev), 'fold': a.fold,
        'train_ids_sha256': hashlib.sha256('\n'.join(train_ids).encode()).hexdigest(),
        'holdout_ids_sha256': hashlib.sha256('\n'.join(hold_ids).encode()).hexdigest(),
        'logs': logs,
    }, indent=2, default=str) + '\n')
    (out / 'label_isolation.json').write_text(json.dumps({
        'fold': a.fold, 'train_n': len(lb_train), 'holdout_n': len(lb_hold),
        'train_holdout_overlap': len(set(train_ids) & hold_set),
        'holdout_labels_used_in_training': False,
        'holdout_in_unlabeled_corpus': False,
        'raw_csv_read': False, 'dev_read': False, 'test_read': False,
    }, indent=2) + '\n')
    print(json.dumps({'arm': a.arm, 'lambda': lam, 'raw': res['raw'],
                      'vrr': res['vrr']}, indent=2), flush=True)
    print('DONE', out, flush=True)


if __name__ == '__main__':
    main()
