#!/usr/bin/env python3
"""Build SRV-SLSTM vocab + GloVe-300d matrix from the allowed (non-TEST) texts.

Vocab: lowercase whitespace split over all labeled parquets (250/500/1000 x seeds)
       + the 6000 unlabeled pool; min_count=2 (as in the author notebook).
Vectors: GloVe 840B 300d (substitute for GoogleNews word2vec, documented).
OOV: uniform(-0.1, 0.1) as in the notebook; PADDING = zeros.
"""
import glob
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path('/root/autodl-tmp/rankup_project')
CLEAN = BASE / 'data/emobank_protocol_v2_clean'
GLOVE = BASE / 'third_party/glove/glove.840B.300d.txt'
OUT = BASE / 'pretrained/srv_vocab_glove.npz'
OUT_JSON = BASE / 'pretrained/srv_vocab_meta.json'

texts = []
for p in sorted(glob.glob(str(CLEAN / 'labeled/*.parquet'))) + [str(CLEAN / 'unlabeled_pool.parquet')]:
    df = pd.read_parquet(p)
    texts += df['text'].astype(str).tolist()
print('texts', len(texts))

cnt = Counter()
for t in texts:
    for w in t.lower().split():
        cnt[w] += 1

vocab = {'PADDING': 0, 'UNK': 1}
for w, c in cnt.most_common():
    if c >= 2 and w not in vocab:
        vocab[w] = len(vocab)
V = len(vocab)
print('vocab', V, 'tokens', len(cnt))

rng = np.random.default_rng(2026)
emb = np.zeros((V, 300), np.float32)
for w, i in vocab.items():
    if i >= 2:
        emb[i] = rng.uniform(-0.1, 0.1, 300).astype(np.float32)

hit = 0
with open(GLOVE, 'r', encoding='utf-8', errors='ignore') as f:
    for line in f:
        parts = line.rstrip().split(' ')
        if len(parts) != 301:
            continue
        w = parts[0].lower()
        i = vocab.get(w)
        if i is not None and i >= 2:
            emb[i] = np.asarray(parts[1:], dtype=np.float32)
            hit += 1
print('glove_hits', hit, '/', V - 2, 'coverage', round(hit / max(1, V - 2), 4))

np.savez_compressed(OUT, vocab=np.array(list(vocab.keys())), emb=emb)
OUT_JSON.write_text(json.dumps({'n_vocab': V, 'n_texts': len(texts), 'glove_hits': hit,
                                'coverage': hit / max(1, V - 2), 'glove': '840B.300d',
                                'note': 'GloVe 300d substitutes GoogleNews word2vec (both 300d)'}, indent=2))
print('saved', OUT, emb.shape)
