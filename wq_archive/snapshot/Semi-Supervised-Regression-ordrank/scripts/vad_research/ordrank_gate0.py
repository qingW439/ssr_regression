#!/usr/bin/env python3
"""RESEARCH_0009 ORDRANK Gate 0 (offline, train-400 only).

ORDRANK turns the frozen zero-shot MLM VAD scores used by RESEARCH_0007 ZSL
into a scale-free pairwise ordering signal on unlabeled text.  This script
only diagnoses the rank signal and its gradient budget on the 400 seed0/fold0
training labels.  It does not train the VAD model with an optimizer, does not
read DEV/TEST, and does not read the 100 fold-out labels.

Frozen criteria (docs/M1_ORDRANK_PREREG_20261105.md):
  G1 |Spearman| >= 0.30 in >= 2/3 dims
  G2 real macro |rho| >= 0.30 and real - dimswap >= 0.05
  G3 at lambda=1, grad(rank)/grad(sup L1) in [0.01, 10]
  G4 tied-pair fraction < 0.50 in every active dim on the calibration batch
"""
from __future__ import annotations

import fcntl
import hashlib
import json
import sys
from datetime import datetime, timezone, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.stats import pearsonr, spearmanr

ROOT = Path('/root/autodl-tmp/rankup_project')
DATA = ROOT / 'data/emobank_processed'
COMP2 = ROOT / 'Semi-Supervised-Regression-comp2'
WORK = ROOT / 'Semi-Supervised-Regression-ordrank'
BASE = COMP2 / 'outputs/simcse_e0/seed0_fold0/base.pth'
MANIFEST = COMP2 / 'outputs/p0/fold_manifest.json'
WEAK = ROOT / 'Semi-Supervised-Regression-zsl/outputs/zsl/weak_scores.parquet'
PREREG = WORK / 'docs/M1_ORDRANK_PREREG_20261105.md'
OUT = WORK / 'outputs/ordrank'
HISTORY = COMP2 / 'outputs/auto_search/run_history.jsonl'
DIMS = ('V', 'A', 'D')
TAU = 0.05
TOP_FRAC = 0.5
TZ = timezone(timedelta(hours=8))


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def now_iso() -> str:
    return datetime.now(TZ).isoformat(timespec='seconds')


def append_history(entry: dict) -> dict:
    HISTORY.parent.mkdir(parents=True, exist_ok=True)
    with open(HISTORY, 'a+', encoding='utf-8') as f:
        fcntl.flock(f.fileno(), fcntl.LOCK_EX)
        f.seek(0)
        existing = f.read()
        ids = set()
        for line in existing.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                ids.add(json.loads(line).get('run_id'))
            except Exception:
                pass
        before = len([x for x in existing.splitlines() if x.strip()])
        added = []
        for e in ([entry] if isinstance(entry, dict) else entry):
            if e.get('run_id') in ids:
                continue
            f.seek(0, 2)
            f.write(json.dumps(e, ensure_ascii=False, separators=(',', ':')) + '\n')
            added.append(e.get('run_id'))
            ids.add(e.get('run_id'))
        f.flush()
        f.seek(0)
        after = len([x for x in f.read().splitlines() if x.strip()])
        fcntl.flock(f.fileno(), fcntl.LOCK_UN)
    return {'before': before, 'after': after, 'added': added}


def build_corpus():
    sets, texts = [], {}
    for s in (0, 1, 2):
        u = pd.read_parquet(DATA / f'lb500_s{s}' / 'train_ulb.parquet')
        sets.append(set(u['id'].astype(str)))
        for i, t in zip(u['id'], u['text']):
            texts.setdefault(str(i), str(t))
    corpus_ids = sorted(set.intersection(*sets))
    corpus_sha = hashlib.sha256('\n'.join(corpus_ids).encode()).hexdigest()
    return corpus_ids, [texts[i] for i in corpus_ids], corpus_sha


def pairwise_rank_loss(pred, weak, dims, weights, tau=TAU, top_frac=TOP_FRAC):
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


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    man = json.loads(MANIFEST.read_text())
    hold_ids = set(str(i) for i in man['fold_ids']['0'])
    lb = pd.read_parquet(DATA / 'lb500_s0' / 'train_lb.parquet')
    lb['id'] = lb['id'].astype(str)
    lb_tr = lb[~lb['id'].isin(hold_ids)].reset_index(drop=True)
    assert len(lb_tr) == 400, len(lb_tr)
    assert not (set(lb_tr['id']) & hold_ids)
    y_tr = lb_tr.loc[:, ['V_norm', 'A_norm', 'D_norm']].to_numpy(np.float64)

    corpus_ids, corpus_texts, corpus_sha = build_corpus()
    assert not (set(corpus_ids) & hold_ids), 'holdout text in corpus'
    print(f'[data] train={len(lb_tr)} corpus={len(corpus_ids)} '
          f'corpus_sha={corpus_sha[:16]}', flush=True)

    ws = pd.read_parquet(WEAK)
    assert set(ws['split']) <= {'ulb', 'train'}
    wu = ws[ws['split'] == 'ulb'].set_index('id')
    wt = ws[ws['split'] == 'train'].set_index('id')
    missing = [i for i in corpus_ids if i not in wu.index]
    if missing:
        raise RuntimeError(f'{len(missing)} corpus ids missing weak scores')
    w_corpus = wu.loc[corpus_ids, ['w_V', 'w_A', 'w_D']].to_numpy(np.float64)
    w_train = wt.loc[lb_tr['id'].tolist(), ['w_V', 'w_A', 'w_D']].to_numpy(np.float64)
    assert len(w_train) == 400

    # --- G1/G2: rank signal on the 400 training labels ---
    rho, pear, swap_rho, pair_acc = {}, {}, {}, {}
    swap = {'V': 1, 'A': 2, 'D': 0}
    for j, d in enumerate(DIMS):
        rho[d] = float(spearmanr(w_train[:, j], y_tr[:, j]).statistic)
        pear[d] = float(pearsonr(w_train[:, j], y_tr[:, j]).statistic)
        swap_rho[d] = float(spearmanr(w_train[:, swap[d]], y_tr[:, j]).statistic)
        ds = np.sign(w_train[:, j][:, None] - w_train[:, j][None, :])
        dy = np.sign(y_tr[:, j][:, None] - y_tr[:, j][None, :])
        m = ~np.eye(len(y_tr), dtype=bool) & (ds != 0) & (dy != 0)
        pair_acc[d] = float((ds[m] == dy[m]).mean()) if m.sum() else float('nan')
    abs_rho = {d: abs(rho[d]) for d in DIMS}
    true_macro = float(np.mean(list(abs_rho.values())))
    swap_macro = float(np.mean([abs(swap_rho[d]) for d in DIMS]))
    active = [d for d in DIMS if abs_rho[d] >= 0.30]
    raw_w = {d: max(rho[d], 0.0) ** 2 for d in active}
    wsum = sum(raw_w.values())
    weights = {d: float(raw_w[d] / wsum) for d in active} if wsum > 0 else {}
    g1 = len(active) >= 2
    g2 = bool(true_macro >= 0.30 and (true_macro - swap_macro) >= 0.05)
    print(f'[rank] rho={rho} active={active} weights={weights} '
          f'macro={true_macro:.4f} swap={swap_macro:.4f}', flush=True)

    # --- G3/G4: gradient and tie probes on the frozen UVR base ---
    sys.path.insert(0, str(COMP2))
    from scripts.vad_research.train_roberta_vad_supervised import (  # noqa: E402
        RobertaVADRegressor, set_seed)
    from transformers import AutoTokenizer  # noqa: E402

    vt = AutoTokenizer.from_pretrained(str(ROOT / 'pretrained/roberta-base-simcse'),
                                       local_files_only=True, use_fast=True)
    model = RobertaVADRegressor(str(ROOT / 'pretrained/roberta-base-simcse'),
                                dropout=0.1, offline=True).to('cuda')
    ck = torch.load(BASE, map_location='cpu', weights_only=False)
    model.load_state_dict(ck['model'], strict=True)
    dev = torch.device('cuda')

    tr_rows = lb_tr.sample(n=16, random_state=20261105).reset_index(drop=True)
    rng = np.random.default_rng(20261105)
    u_idx = rng.choice(len(corpus_texts), 16, replace=False)
    b_tr = {k: v.to(dev) for k, v in vt(
        tr_rows['text'].astype(str).tolist(), padding=True, truncation=True,
        max_length=128, return_tensors='pt').items()}
    b_u = {k: v.to(dev) for k, v in vt(
        [corpus_texts[i] for i in u_idx], padding=True, truncation=True,
        max_length=128, return_tensors='pt').items()}
    y_b = torch.tensor(tr_rows.loc[:, ['V_norm', 'A_norm', 'D_norm']].to_numpy(np.float32),
                       device=dev)
    w_b = torch.tensor(w_corpus[u_idx].astype(np.float32), device=dev)
    params = [p for p in model.parameters() if p.requires_grad]
    model.train()
    set_seed(1234)
    g_sup = grad_norm(F.l1_loss(model(**b_tr), y_b), params)
    set_seed(1234)
    g_aux = grad_norm(pairwise_rank_loss(model(**b_u), w_b, active, weights), params)
    ratio = float(g_aux / max(g_sup, 1e-12))
    g3 = bool(0.01 <= ratio <= 10.0)
    lam2 = float(0.02 / max(ratio, 1e-12))
    tie_frac = {}
    g4 = True
    for j, d in enumerate(DIMS):
        if d not in active:
            continue
        ds = (w_b[:, j][:, None] - w_b[:, j][None, :]).abs()
        off = ds[~torch.eye(len(w_b), dtype=torch.bool, device=dev)]
        tie_frac[d] = float((off < 1e-9).float().mean())
        if tie_frac[d] >= 0.50:
            g4 = False
    print(f'[G3] g_sup={g_sup:.4f} g_aux={g_aux:.6f} ratio={ratio:.6f} '
          f'lambda_2pct={lam2:.4f} ties={tie_frac}', flush=True)

    # --- save gate result ---
    gate0_pass = bool(g1 and g2 and g3 and g4)
    res = {
        'run_id': 'R20261105-RESEARCH0009-ORDRANK-GATE0',
        'task_id': 'RESEARCH_0009',
        'candidate': 'ORDRANK (Zero-shot Ordinal Rank Distillation)',
        'level': 'offline_gate',
        'n_train_labels': int(len(lb_tr)),
        'n_corpus': int(len(corpus_ids)),
        'corpus_sha256': corpus_sha,
        'dims': list(DIMS),
        'spearman_rho': rho,
        'pearson_r': pear,
        'abs_spearman': abs_rho,
        'dimswap_spearman_rho': swap_rho,
        'true_macro_abs_rho': true_macro,
        'dimswap_macro_abs_rho': swap_macro,
        'pairwise_sign_accuracy': pair_acc,
        'active_dims': active,
        'dim_weights': weights,
        'tau': TAU,
        'top_pair_fraction': TOP_FRAC,
        'grad_sup': g_sup,
        'grad_aux_lambda1': g_aux,
        'grad_ratio': ratio,
        'lambda_for_2pct': lam2,
        'tie_fraction_calibration_batch': tie_frac,
        'checks': {
            'G1_at_least_2_dims_abs_rho_ge_0.30': g1,
            'G2_specificity_ge_0.05_and_macro_ge_0.30': g2,
            'G3_grad_ratio_in_0.01_10': g3,
            'G4_tie_fraction_lt_0.50': g4,
        },
        'gate0_pass': gate0_pass,
        'decision': 'PASS' if gate0_pass else 'NO_GO',
        'base_ckpt': str(BASE),
        'base_ckpt_sha256': sha256_file(BASE),
        'weak_scores_path': str(WEAK),
        'weak_scores_sha256': sha256_file(WEAK),
        'prereg_path': str(PREREG),
        'prereg_sha256': sha256_file(PREREG),
        'script_sha256': sha256_file(Path(__file__)),
        'device': 'cuda',
        'dev_read': False,
        'test_read': False,
        'holdout_labels_used': False,
        'holdout_text_in_corpus': False,
        'ts': now_iso(),
    }
    gate_path = OUT / 'ordrank_gate0.json'
    gate_path.write_text(json.dumps(res, indent=2) + '\n')
    res['gate0_json_sha256'] = sha256_file(gate_path)

    hist = {
        'run_id': res['run_id'],
        'task_id': 'RESEARCH_0009',
        'candidate': res['candidate'],
        'info_source': 'frozen zero-shot MLM VAD scores (RESEARCH_0007 weak_scores.parquet) '
                       'on 6657 unlabeled EmoBank train sentences; no labels, no teacher, no DEV/TEST',
        'level': 'offline_gate',
        'status': 'diagnostic_pass' if gate0_pass else 'no_go',
        'exit_code': 0,
        'ts': res['ts'],
        'command': '/root/autodl-tmp/rankup_project/envs/rankup/bin/python -u '
                   'scripts/vad_research/ordrank_gate0.py',
        'config_hash': 'sha256:' + res['prereg_sha256'],
        'script_sha256': 'sha256:' + res['script_sha256'],
        'gate0_json_sha256': 'sha256:' + res['gate0_json_sha256'],
        'weak_scores_sha256': 'sha256:' + res['weak_scores_sha256'],
        'metrics': {
            'spearman_rho': rho,
            'pairwise_sign_accuracy': pair_acc,
            'true_macro_abs_rho': true_macro,
            'dimswap_macro_abs_rho': swap_macro,
            'active_dims': active,
            'dim_weights': weights,
            'grad_sup': g_sup,
            'grad_aux_lambda1': g_aux,
            'grad_ratio': ratio,
            'tie_fraction': tie_frac,
            'checks': res['checks'],
            'gate0_pass': gate0_pass,
        },
        'matched_control': 'ctrl: same frozen UVR base, same 96-step L1 readout, '
                           'lambda_u=0, same dummy unlabeled/rank forward; not trained '
                           'because Gate 0 is a stop gate',
        'negative_control': 'shuf: identical weak-score matrix with corpus rows permuted '
                            '(seed 20261105), same loss/weights/budget; not trained here',
        'stop_reason': None if gate0_pass else 'Gate 0 failed; see checks and metrics. '
                                               'No GPU training, no seeds 1/2, no scan.',
        'artifacts': [str(gate_path), str(WEAK), str(PREREG),
                      str(WORK / 'scripts/vad_research/ordrank_gate0.py'),
                      str(HISTORY)],
        'dev_read': False,
        'test_read': False,
        'holdout_labels_used': False,
        'gpu_lock': 'Supervisor holds /root/autodl-tmp/rankup_project/supervisor_gpu.lock; '
                    'Worker did not acquire or wrap commands in flock',
    }
    h = append_history(hist)
    print(json.dumps({'gate0_pass': gate0_pass, 'checks': res['checks'],
                      'history': h}, indent=2), flush=True)
    print('DONE', gate_path, flush=True)


if __name__ == '__main__':
    main()
