#!/usr/bin/env python3
"""RESEARCH_0010 ZSPA: build label-free zero-shot side features.

Frozen roberta-base MLM + 24 fixed adjectives x 3 fixed templates.  Produces the
72-d log-probability profile for the 6657 unlabeled corpus, the 400 seed0/fold0
training sentences and the 100 fold-out sentences, then applies an unlabeled-only
transform (per-column z-score + PCA-12 + 9 z-scored pole aggregates = 21 dims).

No VAD label, no student/teacher prediction and no holdout label is read here.
The fold-out texts are scored only as label-free text, exactly like the encoder
itself would encode them at inference.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, RobertaForMaskedLM

ROOT = Path('/root/autodl-tmp/rankup_project')
DATA = ROOT / 'data/emobank_processed'
COMP2 = ROOT / 'Semi-Supervised-Regression-comp2'
WORK = ROOT / 'Semi-Supervised-Regression-zspa'
OUT = WORK / 'outputs/zspa'
PREREG = WORK / 'docs/M1_ZSPA_PREREG_20261105.md'
MANIFEST = COMP2 / 'outputs/p0/fold_manifest.json'
DIMS = ('V', 'A', 'D')

WORDS = {
    'V_high': ['good', 'happy', 'pleasant', 'nice', 'great', 'wonderful', 'positive', 'enjoyable'],
    'V_low': ['bad', 'sad', 'unpleasant', 'awful', 'terrible', 'horrible', 'negative', 'boring'],
    'A_high': ['excited', 'energetic', 'active', 'alert', 'intense', 'lively', 'aroused', 'stimulated'],
    'A_low': ['calm', 'quiet', 'still', 'sleepy', 'dull', 'peaceful', 'relaxed', 'tired'],
    'D_high': ['strong', 'dominant', 'confident', 'powerful', 'certain', 'assertive', 'superior', 'bold'],
    'D_low': ['weak', 'submissive', 'uncertain', 'powerless', 'hesitant', 'passive', 'inferior', 'afraid'],
}
POLES = ('V_high', 'V_low', 'A_high', 'A_low', 'D_high', 'D_low')
TEMPLATES = (
    ' The writer sounds <mask>.',
    ' Overall, it feels <mask>.',
    ' The emotion is <mask>.',
)
N_PCA = 12
PCA_SEED = 20261105


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def build_corpus():
    sets, texts = [], {}
    for s in (0, 1, 2):
        u = pd.read_parquet(DATA / f'lb500_s{s}' / 'train_ulb.parquet')
        sets.append(set(u['id'].astype(str)))
        for i, t in zip(u['id'], u['text']):
            texts.setdefault(str(i), str(t))
    ids = sorted(set.intersection(*sets))
    sha = hashlib.sha256('\n'.join(ids).encode()).hexdigest()
    return ids, [texts[i] for i in ids], sha


def resolve_words(tok):
    single = {}
    for key in POLES:
        ids = []
        for w in WORDS[key]:
            t = tok(' ' + w, add_special_tokens=False)['input_ids']
            if len(t) == 1:
                ids.append(int(t[0]))
        if len(ids) < 4:
            raise RuntimeError(f'fewer than 4 single-token words for {key}: {ids}')
        single[key] = ids
    return single


@torch.inference_mode()
def profile_template(mlm, tok, texts, template, single, dev, bs=64):
    """Return [N, 24] log P(word | context) at the template mask."""
    mask_id = tok.mask_token_id
    tpl_ids = tok(template, add_special_tokens=False)['input_ids']
    if tpl_ids.count(mask_id) != 1:
        raise RuntimeError('template must contain exactly one <mask>')
    max_text = 159 - len(tpl_ids)
    cols = [(k, j) for k in POLES for j in range(len(single[k]))]
    out = np.zeros((len(texts), len(cols)), np.float64)
    pos = 0
    for i in range(0, len(texts), bs):
        rows = []
        for t in texts[i:i + bs]:
            ids = tok(t, add_special_tokens=False, truncation=True,
                      max_length=max_text)['input_ids']
            rows.append([tok.bos_token_id] + ids + tpl_ids + [tok.eos_token_id])
        L = max(len(r) for r in rows)
        input_ids = torch.full((len(rows), L), tok.pad_token_id, dtype=torch.long)
        attn = torch.zeros((len(rows), L), dtype=torch.long)
        for k, r in enumerate(rows):
            input_ids[k, :len(r)] = torch.tensor(r, dtype=torch.long)
            attn[k, :len(r)] = 1
        enc = {'input_ids': input_ids.to(dev), 'attention_mask': attn.to(dev)}
        logp = F.log_softmax(mlm(**enc).logits.float(), dim=-1)
        mp = (enc['input_ids'] == mask_id).float().argmax(1)
        row_logp = logp[torch.arange(logp.size(0), device=dev), mp]
        for c, (k, j) in enumerate(cols):
            out[pos:pos + len(rows), c] = row_logp[:, single[k][j]].cpu().numpy()
        pos += len(rows)
    return out, cols


def zscore_fit(X):
    mu = X.mean(0)
    sd = X.std(0)
    sd = np.where(sd < 1e-8, 1.0, sd)
    return mu, sd


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--out-dir', type=Path, default=OUT)
    ap.add_argument('--max-rows', type=int, default=0, help='debug only')
    a = ap.parse_args()
    if a.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but not available')
    dev = torch.device(a.device if torch.cuda.is_available() else 'cpu')
    out_dir = a.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    man = json.loads(MANIFEST.read_text())
    hold_ids = [str(i) for i in man['fold_ids']['0']]
    lb = pd.read_parquet(DATA / 'lb500_s0' / 'train_lb.parquet')
    lb['id'] = lb['id'].astype(str)
    hold_set = set(hold_ids)
    lb_train = lb[~lb['id'].isin(hold_set)].reset_index(drop=True)
    lb_hold = lb[lb['id'].isin(hold_set)].reset_index(drop=True)
    if len(lb_train) != 400 or len(lb_hold) != 100:
        raise RuntimeError(f'bad fold sizes {len(lb_train)} {len(lb_hold)}')
    corpus_ids, corpus_texts, corpus_sha = build_corpus()
    if set(corpus_ids) & hold_set:
        raise RuntimeError('holdout id inside unlabeled corpus')
    if set(corpus_ids) & set(lb_train['id']):
        raise RuntimeError('labeled train id inside unlabeled corpus')

    train_ids = lb_train['id'].tolist()
    hold_ids = lb_hold['id'].tolist()
    all_ids = corpus_ids + train_ids + hold_ids
    all_texts = corpus_texts + lb_train['text'].astype(str).tolist() + lb_hold['text'].astype(str).tolist()
    if len(set(all_ids)) != len(all_ids):
        raise RuntimeError('duplicate ids across splits')
    if a.max_rows:
        all_ids, all_texts = all_ids[:a.max_rows], all_texts[:a.max_rows]
    splits = np.array(['ulb'] * len(corpus_ids) + ['train'] * len(train_ids) + ['holdout'] * len(hold_ids))
    if a.max_rows:
        splits = splits[:a.max_rows]
    print(f'[data] corpus={len(corpus_ids)} train={len(train_ids)} hold={len(hold_ids)} total={len(all_ids)} '
          f'corpus_sha={corpus_sha[:16]}', flush=True)

    tok = AutoTokenizer.from_pretrained(str(ROOT / 'pretrained/roberta-base'),
                                        local_files_only=True, use_fast=True)
    mlm = RobertaForMaskedLM.from_pretrained(str(ROOT / 'pretrained/roberta-base'),
                                             local_files_only=True).to(dev).eval()
    single = resolve_words(tok)

    prof = []
    colnames = []
    for ti, tpl in enumerate(TEMPLATES):
        p, cols = profile_template(mlm, tok, all_texts, tpl, single, dev)
        prof.append(p)
        colnames += [f't{ti}_{k}_{j}' for (k, j) in cols]
        print(f'[score] template {ti + 1}/{len(TEMPLATES)}', flush=True)
    prof = np.concatenate(prof, axis=1)  # [N, 72]
    if not np.isfinite(prof).all():
        raise RuntimeError('non-finite profile')

    n_corpus = len(corpus_ids)
    p_mu, p_sd = zscore_fit(prof[:n_corpus])
    prof_z = (prof - p_mu) / p_sd

    # PCA-12 via SVD on the unlabeled corpus only, then whiten on the corpus so
    # that every side column is standardized as the pre-registration requires.
    U, S, Vt = np.linalg.svd(prof_z[:n_corpus], full_matrices=False)
    comps = prof_z @ Vt[:N_PCA].T
    c_sd = comps[:n_corpus].std(0)
    c_sd = np.where(c_sd < 1e-8, 1.0, c_sd)
    comps = comps / c_sd
    ev = S ** 2
    ev_ratio = float(ev[:N_PCA].sum() / ev.sum())

    # 9 pole aggregates, z-scored on corpus.
    agg = np.zeros((len(all_ids), 9), np.float64)
    for ti in range(len(TEMPLATES)):
        for di, d in enumerate(DIMS):
            hi = prof[:, ti * 24 + POLES.index(f'{d}_high') * 8:
                      ti * 24 + POLES.index(f'{d}_high') * 8 + 8].mean(1)
            lo = prof[:, ti * 24 + POLES.index(f'{d}_low') * 8:
                      ti * 24 + POLES.index(f'{d}_low') * 8 + 8].mean(1)
            agg[:, ti * 3 + di] = hi - lo
    a_mu, a_sd = zscore_fit(agg[:n_corpus])
    agg_z = (agg - a_mu) / a_sd

    side = np.concatenate([comps, agg_z], axis=1)  # [N, 21]
    side_cols = [f's{i:02d}' for i in range(N_PCA)] + \
                [f'agg_{d}_t{t}' for t in range(len(TEMPLATES)) for d in DIMS]
    if side.shape[1] != 21:
        raise RuntimeError(side.shape)
    if not np.isfinite(side).all():
        raise RuntimeError('non-finite side')
    col_std = side[:n_corpus].std(0)
    if (col_std < 1e-8).any():
        raise RuntimeError('degenerate side column')
    corr = np.corrcoef(side[:n_corpus].T)
    max_abs_corr = float(np.max(np.abs(corr - np.eye(len(side_cols)))))

    df = pd.DataFrame({'id': all_ids, 'split': splits})
    for j, c in enumerate(side_cols):
        df[c] = side[:, j]
    df.to_parquet(out_dir / 'side_features.parquet', index=False)

    raw = pd.DataFrame({'id': all_ids, 'split': splits})
    for j, c in enumerate(colnames):
        raw[c] = prof[:, j]
    raw.to_parquet(out_dir / 'profile_raw.parquet', index=False)

    meta = {
        'candidate': 'ZSPA (Zero-Shot Profile Augmentation)',
        'task_id': 'RESEARCH_0010',
        'n_corpus': int(n_corpus), 'n_train': len(train_ids), 'n_holdout': len(hold_ids),
        'corpus_sha256': corpus_sha,
        'mlm': str(ROOT / 'pretrained/roberta-base'),
        'mlm_config_sha256': sha256_file(ROOT / 'pretrained/roberta-base/config.json'),
        'words': WORDS, 'poles': list(POLES),
        'single_token_ids': single,
        'templates': list(TEMPLATES),
        'n_pca': N_PCA, 'pca_seed': PCA_SEED,
        'pca_whitened_on_corpus': True,
        'pca_explained_variance_ratio_12': ev_ratio,
        'pca_explained_variance_ratio_all': (ev / ev.sum())[:20].tolist(),
        'side_columns': side_cols,
        'side_shape': list(side.shape),
        'side_column_std_corpus': col_std.tolist(),
        'side_max_abs_offdiag_corr_corpus': max_abs_corr,
        'profile_raw_columns': colnames,
        'profile_raw_min': float(prof.min()), 'profile_raw_max': float(prof.max()),
        'side_features_parquet': str(out_dir / 'side_features.parquet'),
        'side_features_sha256': sha256_file(out_dir / 'side_features.parquet'),
        'profile_raw_parquet': str(out_dir / 'profile_raw.parquet'),
        'profile_raw_sha256': sha256_file(out_dir / 'profile_raw.parquet'),
        'prereg_sha256': sha256_file(PREREG) if PREREG.exists() else None,
        'script_sha256': sha256_file(Path(__file__)),
        'holdout_labels_read': False,
        'holdout_text_scored_label_free': True,
        'holdout_in_corpus': False,
        'dev_read': False, 'test_read': False,
        'device': str(dev),
    }
    (out_dir / 'zspa_meta.json').write_text(json.dumps(meta, indent=2) + '\n')
    print(json.dumps({k: meta[k] for k in ('n_corpus', 'n_train', 'n_holdout',
                                           'pca_explained_variance_ratio_12',
                                           'side_max_abs_offdiag_corr_corpus',
                                           'side_features_sha256')}, indent=2))
    print('DONE', out_dir / 'side_features.parquet')


if __name__ == '__main__':
    main()
