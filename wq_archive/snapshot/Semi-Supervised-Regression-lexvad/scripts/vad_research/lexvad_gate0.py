#!/usr/bin/env python3
"""RESEARCH_0008 LexRank Gate 0 (offline, train-400 only).

Candidate: external NRC-VAD v2 English human word norms -> sentence-level V/A/D
scores on unlabeled text -> scale-free pairwise ranking term on the 96-step
readout.

Gate 0 never touches holdout labels.  It checks:
  G1 coverage, G2 lexicon-label rank signal, G3 incremental ridge value on the
  400 training labels (5-fold CV inside 400), G4 gradient budget at lambda=1.
Any failed check stops before GPU training.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler

ROOT = Path('/root/autodl-tmp/rankup_project')
REPO = ROOT / 'Semi-Supervised-Regression-comp2'
WORK = ROOT / 'Semi-Supervised-Regression-lexvad'
sys.path.insert(0, str(REPO))
from semilearn.datasets.nlp_datasets.emobank import NORM_COLUMNS, read_gold  # noqa: E402
from scripts.vad_research.train_roberta_vad_supervised import (  # noqa: E402
    RobertaVADRegressor, set_seed,
)
from scripts.vad_research.train_acvr import encode  # noqa: E402
from scripts.emobank.train_emobank_supervised import metric_report  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

DIMS = ('V', 'A', 'D')
LEXDIR = ROOT / 'data/nrc_vad'
PREREG = WORK / 'docs/M1_LEXRANK_PREREG_20261105.md'
OUT = WORK / 'outputs/lexvad'
LEX_FILES = {
    'V': LEXDIR / 'NRC-VAD_valence_English.tsv',
    'A': LEXDIR / 'NRC-VAD_arousal_English.tsv',
    'D': LEXDIR / 'NRC-VAD_dominance_English.tsv',
}
TOKEN_RE = re.compile(r"[A-Za-z]+(?:['-][A-Za-z]+)?")


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def load_lexicon():
    lex = {}
    for d, p in LEX_FILES.items():
        m = {}
        with open(p, encoding='utf-8') as f:
            for line in f:
                parts = line.rstrip('\n').split('\t')
                if len(parts) >= 2:
                    w = parts[0].strip().lower()
                    try:
                        v = float(parts[1])
                    except ValueError:
                        continue
                    m[w] = v
        lex[d] = m
    return lex


def score_text(text, lex):
    toks = [t.lower() for t in TOKEN_RE.findall(str(text))]
    if not toks:
        return [np.nan, np.nan, np.nan], 0.0, 0
    vals = {d: [] for d in DIMS}
    for t in toks:
        for d in DIMS:
            if t in lex[d]:
                vals[d].append(lex[d][t])
    out = [float(np.mean(vals[d])) if vals[d] else np.nan for d in DIMS]
    n_match = sum(1 for t in toks if any(t in lex[d] for d in DIMS))
    return out, n_match / len(toks), len(toks)


def metrics(y, p):
    m = metric_report(y, p)
    return {
        'macro_mae': float(m['macro_mae_original_scale']),
        'macro_pearson': float(np.mean([m[d]['pearson'] for d in DIMS])),
        'macro_ccc': float(np.mean([m[d]['ccc'] for d in DIMS])),
        'macro_r2': float(np.mean([m[d]['r2'] for d in DIMS])),
        'per_dim': {d: {k: float(m[d][k]) for k in ('mae', 'pearson', 'ccc', 'r2')}
                    for d in DIMS},
    }


def build_corpus():
    sets, texts = [], {}
    for s in (0, 1, 2):
        u = pd.read_parquet(ROOT / f'data/emobank_processed/lb500_s{s}/train_ulb.parquet')
        sets.append(set(u['id'].astype(str)))
        for i, t in zip(u['id'], u['text']):
            texts.setdefault(str(i), str(t))
    ids = sorted(set.intersection(*sets))
    return ids, [texts[i] for i in ids]


def ridge_cv(X, y, folds=5, seed=20261105):
    """5-fold CV inside the 400 labels; alpha by inner 4-fold RidgeCV."""
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(X))
    pred = np.zeros_like(y, dtype=np.float64)
    for f in range(folds):
        te = idx[f::folds]
        tr = np.setdiff1d(idx, te)
        sc = StandardScaler().fit(X[tr])
        Xtr, Xte = sc.transform(X[tr]), sc.transform(X[te])
        m = RidgeCV(alphas=(0.01, 0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0), cv=4)
        m.fit(Xtr, y[tr])
        pred[te] = m.predict(Xte)
    return pred


def rank_loss(pred, w, active, tau=0.05, min_gap=0.10):
    """Pairwise margin ranking loss; pred/w are [B,3] tensors."""
    losses = []
    for j, d in enumerate(DIMS):
        if d not in active:
            continue
        wj = w[:, j]
        pj = pred[:, j]
        n = wj.shape[0]
        ii, jj = torch.triu_indices(n, n, offset=1, device=wj.device)
        gap = wj[ii] - wj[jj]
        keep = gap.abs() >= min_gap
        if keep.sum() == 0:
            continue
        s = torch.sign(gap[keep])
        diff = pj[ii[keep]] - pj[jj[keep]]
        losses.append(F.softplus(-s * diff / tau).mean())
    if not losses:
        return pred.sum() * 0.0
    return torch.stack(losses).mean()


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
    ap = argparse.ArgumentParser()
    ap.add_argument('--manifest', type=Path,
                    default=REPO / 'outputs/p0/fold_manifest.json')
    ap.add_argument('--fold', type=int, default=0)
    ap.add_argument('--data-root', type=Path, default=ROOT / 'data/emobank_processed')
    ap.add_argument('--pretrain-path', type=Path,
                    default=ROOT / 'pretrained/roberta-base-simcse')
    ap.add_argument('--gate-encoder', type=Path,
                    default=ROOT / 'pretrained/roberta-base-simcse',
                    help='label-free encoder for the G3 ridge probe; must not be a label-trained checkpoint')
    ap.add_argument('--base-ckpt', type=Path,
                    default=REPO / 'outputs/simcse_e0/seed0_fold0/base.pth')
    ap.add_argument('--device', default='cuda')
    a = ap.parse_args()
    if a.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but not available')
    dev = torch.device(a.device if torch.cuda.is_available() else 'cpu')
    OUT.mkdir(parents=True, exist_ok=True)

    # --- labels / fold ---
    lb = read_gold(a.data_root / 'lb500_s0/train_lb.parquet', expected_n=500)
    lb['id'] = lb['id'].astype(str)
    man = json.loads(a.manifest.read_text())
    hold_ids = [str(i) for i in man['fold_ids'][str(a.fold)]]
    hold_set = set(hold_ids)
    train_ids = [str(i) for i in lb['id'] if str(i) not in hold_set]
    assert len(train_ids) == 400 and len(hold_ids) == 100
    tr = lb[lb['id'].isin(train_ids)].reset_index(drop=True)
    y = tr.loc[:, list(NORM_COLUMNS)].to_numpy(np.float64)
    assert len(tr) == 400

    # --- lexicon scores ---
    lex = load_lexicon()
    print('[lex] sizes', {d: len(lex[d]) for d in DIMS}, flush=True)
    corpus_ids, corpus_texts = build_corpus()
    assert not (set(corpus_ids) & hold_set), 'holdout id in unlabeled corpus'
    tr_scores, tr_cov, tr_ntok = zip(*[score_text(t, lex) for t in tr['text']])
    ulb_scores, ulb_cov, ulb_ntok = zip(*[score_text(t, lex) for t in corpus_texts])
    tr_scores = np.asarray(tr_scores, np.float64)
    tr_cov = np.asarray(tr_cov, np.float64)
    ulb_scores = np.asarray(ulb_scores, np.float64)
    ulb_cov = np.asarray(ulb_cov, np.float64)
    # label-free corpus means for missing dimensions
    col_mean = np.nanmean(np.vstack([tr_scores, ulb_scores]), axis=0)
    tr_scores = np.where(np.isnan(tr_scores), col_mean, tr_scores)
    ulb_scores = np.where(np.isnan(ulb_scores), col_mean, ulb_scores)

    # --- G1 coverage, G2 rank signal ---
    from scipy.stats import spearmanr, pearsonr
    sent_cov = float(np.mean(ulb_cov > 0))
    tok_cov = float(np.mean(ulb_cov))
    rho, rho_p, pear, pear_p = {}, {}, {}, {}
    for j, d in enumerate(DIMS):
        r, p = spearmanr(tr_scores[:, j], y[:, j])
        rho[d], rho_p[d] = float(r), float(p)
        r2, p2 = pearsonr(tr_scores[:, j], y[:, j])
        pear[d], pear_p[d] = float(r2), float(p2)
    active = [d for j, d in enumerate(DIMS) if abs(rho[d]) >= 0.30]
    G1 = bool(sent_cov >= 0.60 and tok_cov >= 0.50)
    G2 = bool(len(active) >= 2)

    # --- frozen, label-free encoder features for the G3 ridge probe ---
    # The 1600-step base.pth was trained on these same 400 labels, so using it
    # for a ridge CV on those labels would leak. G3 must use the pretrained
    # SimCSE encoder, which has seen no EmoBank label.
    tok = AutoTokenizer.from_pretrained(str(a.pretrain_path),
                                        local_files_only=True, use_fast=True)
    gate_model = RobertaVADRegressor(str(a.gate_encoder), dropout=0.1,
                                     offline=True).to(dev)
    gate_model.eval()
    Xuvr = encode(gate_model.encoder, tr['text'].astype(str).tolist(), tok, dev).numpy()
    # separate label-trained base checkpoint for the G4 gradient-budget probe
    model = RobertaVADRegressor(str(a.pretrain_path), dropout=0.1,
                                offline=True).to(dev)
    ck = torch.load(a.base_ckpt, map_location='cpu', weights_only=False)
    model.load_state_dict(ck['model'], strict=True)
    model.eval()
    Xlex = tr_scores.copy()
    # add coverage as a 4th feature (label-free)
    Xlex4 = np.concatenate([Xlex, tr_cov[:, None]], axis=1)
    rng = np.random.default_rng(20261105)
    Xlex4_shuf = Xlex4[rng.permutation(len(Xlex4))]
    # standardize lex block before concatenation; UVR is already L2-normalized
    Xlex4s = StandardScaler().fit_transform(Xlex4)
    Xlex4s_shuf = StandardScaler().fit_transform(Xlex4_shuf)

    sets = {
        'uvr': Xuvr,
        'lex': Xlex4s,
        'uvr_lex': np.concatenate([Xuvr, Xlex4s], axis=1),
        'uvr_lex_shuf': np.concatenate([Xuvr, Xlex4s_shuf], axis=1),
    }
    preds, mets = {}, {}
    for name, X in sets.items():
        p = ridge_cv(X, y)
        preds[name] = p
        mets[name] = metrics(y, p)
        print(f'[ridge] {name}: {json.dumps(mets[name]["macro_mae"])} '
              f'{json.dumps(mets[name]["macro_ccc"])}', flush=True)
    base = mets['uvr']
    inc = mets['uvr_lex']
    shuf = mets['uvr_lex_shuf']
    d_mae = inc['macro_mae'] - base['macro_mae']
    d_ccc = inc['macro_ccc'] - base['macro_ccc']
    d_mae_shuf = inc['macro_mae'] - shuf['macro_mae']
    d_ccc_shuf = inc['macro_ccc'] - shuf['macro_ccc']
    G3 = bool(d_mae <= -0.0015 and d_ccc >= 0.0030 and
              (d_mae_shuf <= -0.0010 or d_ccc_shuf >= 0.0020))

    # --- G4 gradient budget at lambda=1 ---
    params = [p for p in model.parameters() if p.requires_grad]
    cal_l = tr.sample(n=16, random_state=9901)
    rng_u = np.random.default_rng(7702)
    cal_u = rng_u.choice(len(corpus_texts), size=16, replace=False)
    bcl = {k: v.to(dev) for k, v in tok(cal_l['text'].astype(str).tolist(),
                                        padding=True, truncation=True,
                                        max_length=128, return_tensors='pt').items()}
    ycl = torch.tensor(cal_l.loc[:, list(NORM_COLUMNS)].to_numpy(np.float32), device=dev)
    bcu = {k: v.to(dev) for k, v in tok([corpus_texts[i] for i in cal_u],
                                        padding=True, truncation=True,
                                        max_length=128, return_tensors='pt').items()}
    wcu = torch.tensor(ulb_scores[cal_u], dtype=torch.float32, device=dev)
    model.train()
    set_seed(777)
    g_sup = grad_norm(F.l1_loss(model(**bcl), ycl), params)
    set_seed(777)
    g_aux = grad_norm(rank_loss(model(**bcu), wcu, active), params)
    ratio = float(g_aux / max(g_sup, 1e-12))
    G4 = bool(0.01 <= ratio <= 10.0)

    # --- weak score table for reproducibility ---
    rows = []
    for i, s in zip(tr['id'], tr_scores):
        rows.append({'id': i, 'split': 'train', 'lex_V': s[0], 'lex_A': s[1],
                     'lex_D': s[2]})
    for i, s, c in zip(corpus_ids, ulb_scores, ulb_cov):
        rows.append({'id': i, 'split': 'ulb', 'lex_V': s[0], 'lex_A': s[1],
                     'lex_D': s[2], 'coverage': c})
    # duplicate ids across splits are impossible for the train 500 vs corpus
    pd.DataFrame(rows).to_parquet(OUT / 'weak_scores.parquet', index=False)

    gate_pass = bool(G1 and G2 and G3 and G4)
    decision = 'PASS' if gate_pass else 'NO_GO'
    res = {
        'candidate': 'LexRank (external NRC-VAD human lexicon as a scale-free pairwise ranking prior on unlabeled text)',
        'fold': a.fold,
        'data_seed': 0,
        'n_train': 400,
        'n_holdout': 100,
        'n_corpus': len(corpus_ids),
        'corpus_sha256': hashlib.sha256('\n'.join(corpus_ids).encode()).hexdigest(),
        'lexicon': {d: {'path': str(LEX_FILES[d]), 'sha256': sha256_file(LEX_FILES[d]),
                        'n_words': len(lex[d])} for d in DIMS},
        'coverage': {'sentence_cov_ge1': sent_cov, 'mean_token_cov': tok_cov,
                     'n_corpus': len(corpus_ids)},
        'spearman': rho, 'spearman_p': rho_p, 'pearson': pear, 'pearson_p': pear_p,
        'active_dims': active,
        'ridge_5fold_within_400': mets,
        'delta_uvr_lex_minus_uvr': {'d_mae': d_mae, 'd_ccc': d_ccc,
                                    'd_r2': inc['macro_r2'] - base['macro_r2'],
                                    'd_pearson': inc['macro_pearson'] - base['macro_pearson']},
        'specificity_vs_shuf': {'d_mae': d_mae_shuf, 'd_ccc': d_ccc_shuf},
        'grad': {'g_sup': g_sup, 'g_aux_lambda1': g_aux, 'ratio': ratio,
                 'tau': 0.05, 'min_gap': 0.10},
        'checks': {'G1_coverage': G1, 'G2_rank_signal_ge2dims': G2,
                   'G3_incremental_ridge': G3, 'G4_grad_ratio': G4},
        'gate0_pass': gate_pass,
        'decision': decision,
        'base_ckpt': str(a.base_ckpt), 'base_ckpt_sha256': sha256_file(a.base_ckpt),
        'prereg_sha256': sha256_file(PREREG),
        'script_sha256': sha256_file(Path(__file__)),
        'holdout_labels_used': False, 'dev_read': False, 'test_read': False,
        'timestamp': pd.Timestamp.now(tz='Asia/Shanghai').isoformat(),
    }
    (OUT / 'lexvad_gate0.json').write_text(json.dumps(res, indent=2) + '\n')
    print(json.dumps({'decision': decision, 'checks': res['checks'],
                      'coverage': res['coverage'], 'spearman': rho,
                      'active': active, 'ridge': {k: {'mae': v['macro_mae'],
                      'ccc': v['macro_ccc']} for k, v in mets.items()},
                      'inc': res['delta_uvr_lex_minus_uvr'],
                      'spec': res['specificity_vs_shuf'],
                      'grad_ratio': ratio}, indent=2), flush=True)
    print('GATE0_DONE', OUT / 'lexvad_gate0.json', flush=True)


if __name__ == '__main__':
    main()
