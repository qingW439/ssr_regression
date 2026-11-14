#!/usr/bin/env python3
"""RESEARCH_0011 FTR bounded seed0/fold0 pilot.

Frozen two-stage residual:
  stage 1: matched 96-step pure-supervision readout from the fixed UVR-SimCSE base
           (identical for all arms, one training run)
  stage 2: closed-form ridge on the 21-d label-free zero-shot side profile, target =
           y - cross-fitted stage-1 prediction (cross-fitting inside the 400 train rows)

arms:
  none : residual = 0 (matched pure-supervision control)
  ftr  : real side profile
  shuf : side rows permuted within train and within holdout (negative control)

No DEV/TEST.  The 100 outer-holdout labels are used only after all predictions are frozen.
No checkpoint is saved.  Refuses to overwrite a nonempty output dir.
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
WORK = ROOT / 'Semi-Supervised-Regression-ftr'
PREREG = WORK / 'docs/M1_FTR_PREREG_20261105.md'
SIDE = ROOT / 'Semi-Supervised-Regression-zspa/outputs/zspa_fix1/side_features.parquet'
DIMS = ('V', 'A', 'D')
ALPHAS = (0.1, 1.0, 10.0, 100.0, 1000.0)
N_INNER = 5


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


def collate(tok, max_len=128):
    def f(batch):
        texts = [x[0] for x in batch]
        y = torch.tensor(np.stack([x[1] for x in batch]), dtype=torch.float32)
        ids = [x[2] for x in batch]
        enc = tok(texts, padding=True, truncation=True, max_length=max_len,
                  return_tensors='pt')
        return enc, y, ids
    return f


def train_readout(ids, texts, y, tok, dev, base_ckpt, pretrain, steps,
                  order_seed, init_seed, batch_size=16, lr=5e-6, wd=0.01,
                  clip=1.0, max_len=128):
    sys.path.insert(0, str(REPO))
    from scripts.vad_research.train_roberta_vad_supervised import (  # noqa
        RobertaVADRegressor, set_seed)

    set_seed(init_seed)
    model = RobertaVADRegressor(str(pretrain), dropout=0.1, offline=True).to(dev)
    ck = torch.load(base_ckpt, map_location='cpu', weights_only=False)
    model.load_state_dict(ck['model'], strict=True)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    ds = TextData(ids, texts, y)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=True,
                    collate_fn=collate(tok, max_len),
                    generator=torch.Generator().manual_seed(order_seed))
    it = iter(dl)
    model.train()
    last = None
    for _ in range(steps):
        try:
            b, yy, _ = next(it)
        except StopIteration:
            it = iter(dl)
            b, yy, _ = next(it)
        b = {k: v.to(dev) for k, v in b.items()}
        yy = yy.to(dev)
        pred = model(**b)
        loss = F.l1_loss(pred, yy)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
        opt.step()
        last = float(loss.detach())
    model.eval()
    return model, last


@torch.inference_mode()
def predict(model, ids, texts, tok, dev, max_len=128, bs=32):
    ys = np.zeros((len(ids), 3), np.float64)
    ds = TextData(ids, texts, ys)
    dl = DataLoader(ds, batch_size=bs, shuffle=False, collate_fn=collate(tok, max_len))
    out, got = [], []
    for b, _, bid in dl:
        b = {k: v.to(dev) for k, v in b.items()}
        out.append(model(**b).float().cpu().numpy())
        got.extend(bid)
    P = np.concatenate(out).astype(np.float64)
    order = {k: i for i, k in enumerate(got)}
    return np.stack([P[order[i]] for i in ids]).astype(np.float64)


def fit_ridge(X, Y, alpha):
    mx = X.mean(0)
    my = Y.mean(0)
    Xc = X - mx
    Yc = Y - my
    A = Xc.T @ Xc + alpha * np.eye(X.shape[1])
    W = np.linalg.solve(A, Xc.T @ Yc)
    return {'W': W, 'mx': mx, 'my': my, 'alpha': alpha}


def apply_ridge(model, X):
    return (X - model['mx']) @ model['W'] + model['my']


def std_fit(X):
    m = X.mean(0)
    s = X.std(0)
    s = np.where(s < 1e-12, 1.0, s)
    return m, s


def ridge_cv(X, Y, folds, alphas):
    """Pick alpha by 5-fold CV inside the 400; returns alpha and per-alpha CV MSE."""
    scores = {}
    for a in alphas:
        se, n = 0.0, 0
        for k in range(N_INNER):
            tr = folds != k
            va = folds == k
            m, s = std_fit(X[tr])
            rm = fit_ridge((X[tr] - m) / s, Y[tr], a)
            pred = apply_ridge(rm, (X[va] - m) / s)
            se += float(((pred - Y[va]) ** 2).sum())
            n += Y[va].size
        scores[a] = se / max(n, 1)
    best = min(scores.items(), key=lambda kv: (kv[1], -kv[0]))[0]
    return best, scores


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--fold', type=int, default=0)
    ap.add_argument('--manifest', type=Path, default=REPO / 'outputs/p0/fold_manifest.json')
    ap.add_argument('--data-root', type=Path, default=ROOT / 'data/emobank_processed')
    ap.add_argument('--pretrain-path', type=Path,
                    default=ROOT / 'pretrained/roberta-base-simcse')
    ap.add_argument('--base-ckpt', type=Path,
                    default=REPO / 'outputs/simcse_e0/seed0_fold0/base.pth')
    ap.add_argument('--side-features', type=Path, default=SIDE)
    ap.add_argument('--out-dir', type=Path, required=True)
    ap.add_argument('--steps', type=int, default=96)
    ap.add_argument('--lr', type=float, default=5e-6)
    ap.add_argument('--weight-decay', type=float, default=0.01)
    ap.add_argument('--batch-size', type=int, default=16)
    ap.add_argument('--max-length', type=int, default=128)
    ap.add_argument('--shuffle-seed', type=int, default=20261105)
    ap.add_argument('--bootstrap', type=int, default=10000)
    ap.add_argument('--device', default='cuda')
    a = ap.parse_args()
    if a.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but not available')
    dev = torch.device(a.device if torch.cuda.is_available() else 'cpu')
    out = a.out_dir.resolve()
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f'Refusing to overwrite nonempty output: {out}')
    out.mkdir(parents=True, exist_ok=True)
    print(f'[start] {pd.Timestamp.now(tz="Asia/Shanghai").isoformat()}', flush=True)

    sys.path.insert(0, str(REPO))
    from semilearn.datasets.nlp_datasets.emobank import NORM_COLUMNS, read_gold  # noqa
    from scripts.emobank.train_emobank_supervised import metric_report  # noqa

    # ---- data ----
    split_dir = a.data_root / 'lb500_s0'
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
    txt = {str(r.id): str(r.text) for r in lb.itertuples()}
    y = {str(r.id): np.array([getattr(r, c) for c in NORM_COLUMNS], np.float64)
         for r in lb.itertuples()}
    y_train = np.stack([y[i] for i in train_ids])
    y_hold = np.stack([y[i] for i in hold_ids])
    tr_texts = [txt[i] for i in train_ids]
    ho_texts = [txt[i] for i in hold_ids]

    # ---- side matrix ----
    sdf = pd.read_parquet(a.side_features)
    scols = [c for c in sdf.columns if c not in ('id', 'split')]
    if len(scols) != 21:
        raise RuntimeError(f'expected 21 side columns, got {len(scols)}')
    sidx = sdf.set_index('id')
    S_tr = sidx.loc[train_ids, scols].to_numpy(np.float64)
    S_ho = sidx.loc[hold_ids, scols].to_numpy(np.float64)
    if not (np.isfinite(S_tr).all() and np.isfinite(S_ho).all()):
        raise RuntimeError('non-finite side features')
    print(f'[data] train={len(train_ids)} hold={len(hold_ids)} side_dim=21 '
          f'side_std_mean={S_tr.std(0).mean():.4f}', flush=True)

    # ---- tokenizer + readout ----
    tok = AutoTokenizer.from_pretrained(str(a.pretrain_path), local_files_only=True,
                                        use_fast=True)

    # inner folds over the 400 (deterministic, fixed before results)
    rng = np.random.default_rng(a.shuffle_seed)
    perm = rng.permutation(len(train_ids))
    inner = np.zeros(len(train_ids), np.int64)
    for k in range(N_INNER):
        inner[perm[k::N_INNER]] = k
    print('[inner] fold sizes ' + str(np.bincount(inner, minlength=N_INNER).tolist()),
          flush=True)

    # ---- stage 1a: cross-fitted base predictions on the 400 ----
    oof_base = np.zeros((len(train_ids), 3), np.float64)
    inner_losses = []
    for k in range(N_INNER):
        tr = np.where(inner != k)[0]
        va = np.where(inner == k)[0]
        model, last = train_readout(
            [train_ids[i] for i in tr], [tr_texts[i] for i in tr], y_train[tr],
            tok, dev, a.base_ckpt, a.pretrain_path, a.steps,
            order_seed=17_100 + k, init_seed=2_100 + k, batch_size=a.batch_size,
            lr=a.lr, wd=a.weight_decay, max_len=a.max_length)
        oof_base[va] = predict(model, [train_ids[i] for i in va],
                               [tr_texts[i] for i in va], tok, dev, a.max_length)
        inner_losses.append(last)
        print(f'[inner {k}] n_tr={len(tr)} last_L1={last:.6f} '
              f'oof_rows={len(va)}', flush=True)
        del model
        torch.cuda.empty_cache()

    # ---- stage 1b: outer readout trained on all 400 ----
    outer, outer_last = train_readout(
        train_ids, tr_texts, y_train, tok, dev, a.base_ckpt, a.pretrain_path, a.steps,
        order_seed=17_000, init_seed=2_000, batch_size=a.batch_size,
        lr=a.lr, wd=a.weight_decay, max_len=a.max_length)
    ho_raw = predict(outer, hold_ids, ho_texts, tok, dev, a.max_length)
    oof_raw = oof_base  # cross-fitted, used only to fit the residual
    print(f'[outer] last_L1={outer_last:.6f} holdout_rows={len(hold_ids)}', flush=True)

    # ---- stage 2: residual arms ----
    arms = {}
    shuf_rng = np.random.default_rng(a.shuffle_seed)
    S_tr_shuf = S_tr[shuf_rng.permutation(len(S_tr))]
    S_ho_shuf = S_ho[shuf_rng.permutation(len(S_ho))]
    resid_target = y_train - oof_raw

    for arm, Str, Sho in (('none', None, None), ('ftr', S_tr, S_ho),
                          ('shuf', S_tr_shuf, S_ho_shuf)):
        rec = {'arm': arm}
        if arm == 'none':
            rec.update({'alpha': 0.0, 'alpha_cv': None,
                        'holdout_final': ho_raw.copy(), 'const': 0.0})
        else:
            alpha, cv = ridge_cv(Str, resid_target, inner, ALPHAS)
            m, s = std_fit(Str)
            rm = fit_ridge((Str - m) / s, resid_target, alpha)
            resid_ho = apply_ridge(rm, (Sho - m) / s)
            rec.update({
                'alpha': float(alpha), 'alpha_cv': {str(k): float(v) for k, v in cv.items()},
                'holdout_residual': resid_ho,
                'holdout_final': ho_raw + resid_ho,
                'ridge_W_norm': float(np.linalg.norm(rm['W'])),
                'residual_std_train': float(resid_target.std(0).mean()),
                'residual_std_holdout_applied': float(resid_ho.std(0).mean()),
            })
        arms[arm] = rec
        print(f'[arm {arm}] alpha={rec["alpha"]} '
              f'resid_ho_std={rec.get("residual_std_holdout_applied", 0.0):.6f}',
              flush=True)

    # ---- metrics ----
    def metrics(yy, pp):
        m = metric_report(yy, pp)
        out_m = {
            'macro_mae': float(m['macro_mae_original_scale']),
            'macro_pearson': float(np.mean([m[d]['pearson'] for d in DIMS])),
            'macro_ccc': float(np.mean([m[d]['ccc'] for d in DIMS])),
            'macro_r2': float(np.mean([m[d]['r2'] for d in DIMS])),
            'per_dim': {d: {k: float(m[d][k]) for k in ('mae', 'pearson', 'ccc', 'r2')}
                        for d in DIMS},
            'pred_std': {d: float(pp[:, i].std()) for i, d in enumerate(DIMS)},
            'true_std': {d: float(yy[:, i].std()) for i, d in enumerate(DIMS)},
            'sd_ratio': {d: float(pp[:, i].std() / max(yy[:, i].std(), 1e-12))
                         for i, d in enumerate(DIMS)},
            'mean_bias': {d: float((pp[:, i] - yy[:, i]).mean()) for i, d in enumerate(DIMS)},
            'out_of_range_count': int(m['out_of_range_count']),
        }
        return out_m

    result = {'raw': {}, 'final': {}}
    for arm in ('none', 'ftr', 'shuf'):
        result['raw'][arm] = metrics(y_hold, ho_raw)
        result['final'][arm] = metrics(y_hold, arms[arm]['holdout_final'])

    def delta(arm_a, arm_b, basis='final'):
        A = result[basis][arm_a]
        B = result[basis][arm_b]
        return {'d_mae': A['macro_mae'] - B['macro_mae'],
                'd_ccc': A['macro_ccc'] - B['macro_ccc'],
                'd_r2': A['macro_r2'] - B['macro_r2'],
                'd_pearson': A['macro_pearson'] - B['macro_pearson'],
                'per_dim_mae': {d: A['per_dim'][d]['mae'] - B['per_dim'][d]['mae'] for d in DIMS},
                'per_dim_ccc': {d: A['per_dim'][d]['ccc'] - B['per_dim'][d]['ccc'] for d in DIMS}}

    deltas = {
        'final_ftr_minus_none': delta('ftr', 'none'),
        'final_ftr_minus_shuf': delta('ftr', 'shuf'),
        'final_shuf_minus_none': delta('shuf', 'none'),
        'raw_ftr_minus_none': delta('ftr', 'none', 'raw'),
        'raw_ftr_minus_shuf': delta('ftr', 'shuf', 'raw'),
    }

    # ---- paired bootstrap over the 100 holdout rows (report only) ----
    rngb = np.random.default_rng(20261106)
    boot = {}
    n = len(hold_ids)
    idxs = rngb.integers(0, n, size=(a.bootstrap, n))
    for name, pa, pb in (('ftr_minus_none', 'ftr', 'none'),
                         ('ftr_minus_shuf', 'ftr', 'shuf')):
        maes, cccs, r2s = [], [], []
        for ix in idxs:
            ya, yb = y_hold[ix], y_hold[ix]
            A = metric_report(ya, arms[pa]['holdout_final'][ix])
            B = metric_report(yb, arms[pb]['holdout_final'][ix])
            maes.append(A['macro_mae_original_scale'] - B['macro_mae_original_scale'])
            cccs.append(np.mean([A[d]['ccc'] - B[d]['ccc'] for d in DIMS]))
            r2s.append(np.mean([A[d]['r2'] - B[d]['r2'] for d in DIMS]))
        boot[name] = {
            'd_mae': {'mean': float(np.mean(maes)),
                      'ci95': [float(np.percentile(maes, 2.5)),
                               float(np.percentile(maes, 97.5))]},
            'd_ccc': {'mean': float(np.mean(cccs)),
                      'ci95': [float(np.percentile(cccs, 2.5)),
                               float(np.percentile(cccs, 97.5))]},
            'd_r2': {'mean': float(np.mean(r2s)),
                     'ci95': [float(np.percentile(r2s, 2.5)),
                              float(np.percentile(r2s, 97.5))]},
        }

    # ---- frozen gate ----
    d_none = deltas['final_ftr_minus_none']
    d_shuf = deltas['final_ftr_minus_shuf']
    per_dim_r2 = result['final']['ftr']['per_dim']
    sd_drop = {d: result['final']['none']['sd_ratio'][d]
               - result['final']['ftr']['sd_ratio'][d] for d in DIMS}
    checks = {
        'P1_ftr_mae_le_-0.0020': bool(d_none['d_mae'] <= -0.0020),
        'P2_ftr_ccc_ge_+0.0050': bool(d_none['d_ccc'] >= 0.0050),
        'P3_specific_vs_shuf': bool(d_shuf['d_mae'] <= -0.0010 or d_shuf['d_ccc'] >= 0.0030),
        'P4_no_dim_r2_below_-0.10': bool(all(per_dim_r2[d]['r2'] >= -0.10 for d in DIMS)),
        'P5_no_sd_ratio_drop_gt_0.03': bool(all(sd_drop[d] <= 0.03 for d in DIMS)),
    }
    decision = 'GO_CANDIDATE' if all(checks.values()) else 'NO-GO'

    # ---- write ----
    df = pd.DataFrame({'id': hold_ids, 'fold': a.fold})
    for j, d in enumerate(DIMS):
        df[f'y_{d}'] = y_hold[:, j]
        df[f'raw_{d}'] = ho_raw[:, j]
        for arm in ('none', 'ftr', 'shuf'):
            df[f'final_{arm}_{d}'] = arms[arm]['holdout_final'][:, j]
    df.to_parquet(out / 'oof_predictions.parquet', index=False)

    res = {
        'candidate': 'FTR (Frozen Two-stage Residual)',
        'task_id': 'RESEARCH_0011',
        'arm_definition': {'none': 'matched 96-step pure-supervision control, residual=0',
                           'ftr': 'closed-form ridge residual on 21-d label-free zero-shot profile',
                           'shuf': 'same, side rows permuted within train and holdout (20261105)'},
        'fold': a.fold, 'data_seed': 0, 'n_holdout': int(len(df)),
        'n_train': 400, 'steps': a.steps, 'lr': a.lr,
        'bootstrap_B': a.bootstrap,
        'result': result, 'deltas': deltas, 'paired_bootstrap': boot,
        'checks': checks, 'gate1_decision': decision,
        'sd_ratio_drop_vs_none': sd_drop,
        'alpha_grid': list(ALPHAS), 'alpha_chosen': {k: arms[k]['alpha']
                                                     for k in ('none', 'ftr', 'shuf')},
        'alpha_cv': {k: arms[k]['alpha_cv'] for k in ('ftr', 'shuf')},
        'ridge_W_norm': {k: arms[k].get('ridge_W_norm') for k in ('ftr', 'shuf')},
        'inner_losses_last': inner_losses, 'outer_loss_last': outer_last,
        'side_features': str(a.side_features),
        'side_features_sha256': sha256_file(a.side_features),
        'base_ckpt': str(a.base_ckpt), 'base_ckpt_sha256': sha256_file(a.base_ckpt),
        'prereg_sha256': sha256_file(PREREG),
        'script_sha256': sha256_file(Path(__file__)),
        'train_ids_sha256': hashlib.sha256('\n'.join(train_ids).encode()).hexdigest(),
        'holdout_ids_sha256': hashlib.sha256('\n'.join(hold_ids).encode()).hexdigest(),
        'holdout_labels_used_in_fitting': False,
        'dev_read': False, 'test_read': False, 'checkpoint_saved': False,
    }
    (out / 'ftr_metrics.json').write_text(json.dumps(res, indent=2) + '\n')
    (out / 'run_config.json').write_text(json.dumps(
        {**vars(a), 'device': str(dev)}, indent=2, default=str) + '\n')
    (out / 'label_isolation.json').write_text(json.dumps({
        'outer_fold': a.fold, 'train_n': 400, 'holdout_n': 100,
        'train_holdout_overlap': len(set(train_ids) & hold_set),
        'inner_folds': N_INNER,
        'holdout_labels_used_in_fitting': False,
        'holdout_labels_used_for_metrics_only': True,
        'side_features_label_free': True,
        'dev_read': False, 'test_read': False,
    }, indent=2) + '\n')

    payload = {
        'config_hash': sha256_file(PREREG),
        'prereg_sha256': sha256_file(PREREG),
        'script_sha256': sha256_file(Path(__file__)),
        'metrics': {
            'raw': {k: result['raw'][k] for k in ('none', 'ftr', 'shuf')},
            'final': {k: result['final'][k] for k in ('none', 'ftr', 'shuf')},
            'deltas': deltas, 'paired_bootstrap': boot, 'checks': checks,
            'alpha_chosen': {k: arms[k]['alpha'] for k in ('none', 'ftr', 'shuf')},
            'alpha_cv': {k: arms[k]['alpha_cv'] for k in ('ftr', 'shuf')},
        },
        'gate1_decision': decision,
    }
    (out / 'history_payload.json').write_text(json.dumps(payload, indent=2) + '\n')
    print(json.dumps({'decision': decision, 'checks': checks,
                      'final': {k: {m: result['final'][k][m]
                                    for m in ('macro_mae', 'macro_ccc', 'macro_r2')}
                                for k in ('none', 'ftr', 'shuf')},
                      'deltas': {k: {m: v for m, v in d.items()
                                     if m in ('d_mae', 'd_ccc', 'd_r2')}
                                 for k, d in deltas.items()}}, indent=2))
    print('DONE', out)


if __name__ == '__main__':
    main()
