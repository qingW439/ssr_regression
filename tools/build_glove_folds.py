#!/usr/bin/env python3
"""Build per-fold GloVe subsets from frozen unlabeled + that fold's train tokens.

No outer holdout, Dev, or TEST text is read. A single pass over the GloVe text
collects the requested vectors for all 45 (budget, seed, fold) units.
"""
import json
import re
import sys
from pathlib import Path

import numpy as np

A = Path('/root/autodl-tmp/rankup_project')
REPO = A / 'ssr_clean'
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(REPO / 'src')); sys.path.insert(0, str(REPO / 'src/hdtm'))
from budget_protocol import BudgetProtocol  # noqa: E402

GLOVE = A / 'third_party/glove/glove.840B.300d.txt'
OUT = A / 'pretrained/glove_folds'


def tok(s):
    s = str(s).lower(); s = re.sub(r'http\S+', ' ', s)
    s = re.sub(r"[^a-z0-9' ]+", ' ', s)
    return s.replace("'", '').split()


def main():
    _, utext = BudgetProtocol(1000, 0, 0).load_unlabeled()
    unlab = {w for t in utext for w in tok(t)}
    folds = []
    token_to_folds = {}
    for b in (250, 500, 1000):
        for s in range(3):
            for f in range(5):
                tr, _ = BudgetProtocol(b, s, f).student_unit()
                need = unlab | {w for t in tr['text'] for w in tok(t)}
                key = f'b{b}_s{s}_f{f}'
                idx = len(folds)
                folds.append((key, need, {}))
                for w in need:
                    token_to_folds.setdefault(w, []).append(idx)
    print('folds', len(folds), 'needed tokens', len(token_to_folds), flush=True)
    with open(GLOVE, 'r', encoding='utf-8', errors='ignore') as f:
        for line in f:
            p = line.rstrip().split(' ')
            if len(p) != 301:
                continue
            ids = token_to_folds.get(p[0])
            if not ids:
                continue
            v = np.asarray(p[1:], dtype=np.float32)
            for i in ids:
                folds[i][2][p[0]] = v
    OUT.mkdir(parents=True, exist_ok=True)
    report = {}
    for key, need, found in folds:
        words = sorted(found)
        vec = np.stack([found[w] for w in words]) if words else np.zeros((0, 300), np.float32)
        np.savez_compressed(OUT / f'{key}.npz', words=np.array(words, dtype=object), vectors=vec)
        report[key] = {'needed': len(need), 'found': len(words), 'coverage': len(words) / max(1, len(need))}
    (OUT / 'coverage.json').write_text(json.dumps(report, indent=2))
    print(json.dumps({'min': min(v['coverage'] for v in report.values()),
                      'mean': float(np.mean([v['coverage'] for v in report.values()])),
                      'max': max(v['coverage'] for v in report.values())}, indent=1))


if __name__ == '__main__':
    main()
