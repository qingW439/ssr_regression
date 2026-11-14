#!/usr/bin/env python3
"""RESEARCH_0005 ASC gate 0.

Offline/representation diagnostics for Adjacent-Sentence Contrastive (ASC).
No training, no DEV/TEST, only seed0 fold0 train labels and the 6657-sentence
unlabeled corpus (intersection of the three seed pools).

Checks are fixed in docs/M1_ASC_PREREG_20261105.md:
  G1 coverage of same-document adjacent sentences in the unlabeled corpus
  G2 VAD locality: nearest same-document labeled train pairs vs random cross-doc pairs
  G3 representation locality: frozen-base cosine of adjacent vs random cross-doc pairs
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path('/root/autodl-tmp/rankup_project')
DATA = ROOT / 'data/emobank_processed'
COMP2 = ROOT / 'Semi-Supervised-Regression-comp2'
WORK = ROOT / 'Semi-Supervised-Regression-asc'
BASE = COMP2 / 'outputs/simcse_e0/seed0_fold0/base.pth'
MANIFEST = COMP2 / 'outputs/p0/fold_manifest.json'
PREREG = WORK / 'docs/M1_ASC_PREREG_20261105.md'
OUT = WORK / 'outputs/asc/asc_gate0.json'

sys.path.insert(0, str(COMP2))
from scripts.vad_research.train_roberta_vad_supervised import RobertaVADRegressor  # noqa: E402
from scripts.vad_research.train_acvr import encode  # noqa: E402
from semilearn.datasets.nlp_datasets.emobank import read_gold  # noqa: E402

DIMS = ('V', 'A', 'D')


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def parse_id(i: str):
    m = re.match(r'^(.*)_(\d+)_(\d+)$', str(i))
    return (m.group(1), int(m.group(2)), int(m.group(3))) if m else None


def boot_diff_ci(adj_vals, rand_vals, B=10000, seed=20261105):
    """Independent bootstrap CI for mean(rand)-mean(adj)."""
    rng = np.random.default_rng(seed)
    a = np.asarray(adj_vals, np.float64)
    r = np.asarray(rand_vals, np.float64)
    da = rng.choice(a, size=(B, len(a)), replace=True).mean(1)
    dr = rng.choice(r, size=(B, len(r)), replace=True).mean(1)
    d = dr - da
    return [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]


def main():
    import torch
    from transformers import AutoTokenizer

    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    man = json.loads(MANIFEST.read_text())
    hold_ids = set(man['fold_ids']['0'])
    lb = read_gold(DATA / 'lb500_s0' / 'train_lb.parquet', expected_n=500)
    lb_tr = lb[~lb['id'].isin(hold_ids)].reset_index(drop=True)
    assert len(lb_tr) == 400

    # Unlabeled corpus: intersection of the three seed pools.
    sets, texts = [], {}
    for s in (0, 1, 2):
        u = pd.read_parquet(DATA / f'lb500_s{s}' / 'train_ulb.parquet')
        sets.append(set(u['id']))
        texts.update(dict(zip(u['id'], u['text'])))
    corpus_ids = sorted(set.intersection(*sets))
    corpus_texts = [texts[i] for i in corpus_ids]
    corpus_set = set(corpus_ids)
    corpus_sha = hashlib.sha256('\n'.join(corpus_ids).encode()).hexdigest()

    # Document-ordered rows, restricting to the unlabeled corpus.
    rows = []
    for i in corpus_ids:
        p = parse_id(i)
        if p:
            rows.append({'id': i, 'doc': p[0], 'start': p[1], 'end': p[2]})
    cdf = pd.DataFrame(rows)
    adj_pairs = []
    covered = set()
    for _, g in cdf.sort_values(['doc', 'start']).groupby('doc'):
        g = g.sort_values('start').reset_index(drop=True)
        for k in range(len(g) - 1):
            a, b = g.iloc[k], g.iloc[k + 1]
            adj_pairs.append((a['id'], b['id']))
            covered.add(a['id'])
            covered.add(b['id'])
    coverage = len(covered) / len(corpus_ids)
    n_parsed = len(cdf)

    # G2: nearest same-document labeled train pairs, and equal-size random cross-doc pairs.
    lbp = []
    for _, r in lb_tr.iterrows():
        p = parse_id(r['id'])
        if p:
            lbp.append({'id': r['id'], 'doc': p[0], 'start': p[1],
                        'V': r['V_norm'], 'A': r['A_norm'], 'D': r['D_norm']})
    ldf = pd.DataFrame(lbp)
    same_pairs = []
    for _, g in ldf.sort_values(['doc', 'start']).groupby('doc'):
        g = g.sort_values('start').reset_index(drop=True)
        for k in range(len(g) - 1):
            same_pairs.append((g.iloc[k], g.iloc[k + 1]))

    rng = np.random.default_rng(20261105)
    rand_pairs = []
    idx = ldf.index.to_numpy()
    attempts = 0
    while len(rand_pairs) < len(same_pairs) and attempts < 2_000_000:
        attempts += 1
        i, j = rng.choice(idx, 2, replace=False)
        a, b = ldf.loc[i], ldf.loc[j]
        if a['doc'] != b['doc']:
            rand_pairs.append((a, b))

    affect = {}
    for dim in DIMS:
        av = np.array([abs(a[dim] - b[dim]) for a, b in same_pairs], np.float64)
        rv = np.array([abs(a[dim] - b[dim]) for a, b in rand_pairs], np.float64)
        affect[dim] = {
            'adj_mean': float(av.mean()),
            'rand_mean': float(rv.mean()),
            'diff_rand_minus_adj': float(rv.mean() - av.mean()),
            'ci95_diff': boot_diff_ci(av, rv),
            'n_adj': int(len(av)), 'n_rand': int(len(rv)),
        }
    diffs = np.array([affect[d]['diff_rand_minus_adj'] for d in DIMS])
    g2_positive_dims = int((diffs > 0).sum())
    g2_macro = float(diffs.mean())
    g2_max_reverse = float(max(affect[d]['adj_mean'] - affect[d]['rand_mean'] for d in DIMS))
    g2 = bool(g2_positive_dims >= 2 and g2_macro > 0.001 and g2_max_reverse <= 0.010)

    # G3: frozen-base representation locality.
    tok = AutoTokenizer.from_pretrained(str(ROOT / 'pretrained/roberta-base-simcse'),
                                        local_files_only=True, use_fast=True)
    model = RobertaVADRegressor(str(ROOT / 'pretrained/roberta-base-simcse'),
                                dropout=0.1, offline=True)
    ck = torch.load(BASE, map_location='cpu', weights_only=False)
    model.load_state_dict(ck['model'], strict=True)
    model.to(dev).eval()
    feats = encode(model.encoder, corpus_texts, tok, dev, bs=64).numpy()
    id2row = {i: k for k, i in enumerate(corpus_ids)}
    cos_adj = np.array([float(np.dot(feats[id2row[a]], feats[id2row[b]])) for a, b in adj_pairs],
                       np.float64)
    # Equal-size random cross-document pair sample.
    cos_rand = []
    tries = 0
    while len(cos_rand) < len(cos_adj) and tries < 3_000_000:
        tries += 1
        k1, k2 = rng.integers(0, len(corpus_ids), 2)
        if k1 == k2:
            continue
        p1, p2 = parse_id(corpus_ids[k1]), parse_id(corpus_ids[k2])
        if p1 and p2 and p1[0] != p2[0]:
            cos_rand.append(float(np.dot(feats[k1], feats[k2])))
    cos_rand = np.array(cos_rand, np.float64)
    repr_diff = float(cos_adj.mean() - cos_rand.mean())
    repr_ci = boot_diff_ci(cos_rand, cos_adj)
    g3 = bool(repr_diff >= 0.010 and repr_ci[0] > 0.0)

    g1 = bool(coverage >= 0.85)
    res = {
        'run_id': 'R20261105-RESEARCH0005-ASC-GATE0',
        'candidate': 'ASC (Adjacent-Sentence Contrastive)',
        'level': 'offline_gate',
        'n_corpus': len(corpus_ids),
        'n_corpus_parsed': n_parsed,
        'n_adj_pairs': len(adj_pairs),
        'coverage': float(coverage),
        'n_train_labels': 400,
        'n_same_doc_labeled_pairs': len(same_pairs),
        'n_random_cross_doc_pairs': len(rand_pairs),
        'affect_locality': affect,
        'affect_checks': {
            'positive_dims': g2_positive_dims,
            'macro_diff': g2_macro,
            'max_reverse_dim': g2_max_reverse,
        },
        'repr_locality': {
            'adj_mean_cos': float(cos_adj.mean()),
            'rand_mean_cos': float(cos_rand.mean()),
            'diff_adj_minus_rand': repr_diff,
            'ci95_diff': repr_ci,
            'n_adj': int(len(cos_adj)), 'n_rand': int(len(cos_rand)),
        },
        'checks': {'G1_coverage_ge_0.85': g1, 'G2_affect_locality': g2,
                   'G3_repr_locality': g3},
        'gate0_pass': bool(g1 and g2 and g3),
        'base_ckpt': str(BASE),
        'base_ckpt_sha256': sha256_file(BASE),
        'corpus_sha256': corpus_sha,
        'prereg_sha256': sha256_file(PREREG),
        'script_sha256': sha256_file(Path(__file__)),
        'device': str(dev),
        'dev_read': False,
        'test_read': False,
        'holdout_labels_used': False,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, indent=2) + '\n')
    print(json.dumps(res, indent=2))
    print('DONE', OUT)


if __name__ == '__main__':
    main()
