#!/usr/bin/env python3
"""Build a GloVe subset for HPL using only the frozen 6000 unlabeled texts.

No holdout, dev, or test text is read for the vocabulary. The subset is checked
against the source file for a sample of tokens and stores the source SHA256.
"""
import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np

A = Path('/root/autodl-tmp/rankup_project')
REPO = A / 'ssr_clean'
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(REPO / 'src')); sys.path.insert(0, str(REPO / 'src/hdtm'))
from budget_protocol import BudgetProtocol  # noqa: E402


def tok(s):
    s = str(s).lower(); s = re.sub(r'http\S+', ' ', s)
    s = re.sub(r"[^a-z0-9' ]+", ' ', s)
    return s.replace("'", '').split()


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for c in iter(lambda: f.read(1 << 20), b''):
            h.update(c)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--glove', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--dim', type=int, default=300)
    a = ap.parse_args()
    P = BudgetProtocol(1000, 0, 0)
    _, texts = P.load_unlabeled()
    need = sorted({w for t in texts for w in tok(t)})
    need_set = set(need)
    found = {}
    with open(a.glove, 'r', encoding='utf-8', errors='ignore') as f:
        for line in f:
            parts = line.rstrip().split(' ')
            if len(parts) != a.dim + 1 or parts[0] not in need_set:
                continue
            found[parts[0]] = np.asarray(parts[1:], dtype=np.float32)
    words = [w for w in need if w in found]
    vec = np.stack([found[w] for w in words]) if words else np.zeros((0, a.dim), np.float32)
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, words=np.array(words, dtype=object), vectors=vec)
    meta = {'source': str(Path(a.glove).resolve()), 'source_sha256': sha(a.glove),
            'corpus': 'frozen 6000 unlabeled', 'corpus_ids_sha256': P.u_ids_sha256(),
            'dim': a.dim, 'needed_tokens': len(need), 'found_tokens': len(words),
            'coverage': len(words) / max(1, len(need)), 'out': str(out)}
    (out.with_suffix('.json')).write_text(json.dumps(meta, indent=2))
    # sample verification against source
    sample = words[:20]
    check = {}
    with open(a.glove, 'r', encoding='utf-8', errors='ignore') as f:
        for line in f:
            p = line.rstrip().split(' ')
            if p and p[0] in sample:
                check[p[0]] = np.asarray(p[1:], dtype=np.float32)
    bad = 0
    for i, w in enumerate(sample):
        if not np.allclose(vec[i], check[w], atol=1e-5):
            bad += 1
    meta['sample_checked'] = len(sample); meta['sample_mismatch'] = bad
    (out.with_suffix('.json')).write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=1))


if __name__ == '__main__':
    main()
