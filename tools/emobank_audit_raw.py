#!/usr/bin/env python3
"""Raw EmoBank TRAIN/DEV integrity audit (TEST is never parsed into a dataframe)."""
import csv
import hashlib
import json
import unicodedata
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

A = Path('/root/autodl-tmp/rankup_project')
SRC = A / 'data/emobank_source/EmoBank/corpus/emobank.csv'
TRAIN_ONLY = A / 'data/emobank_source/EmoBank/corpus/train_only.csv'
DEV = A / 'data/emobank_processed/dev_gold.parquet'
OUT = A / 'data/emobank_protocol_v2/audit'
OUT.mkdir(parents=True, exist_ok=True)
LABELS = ('V', 'A', 'D')


def norm_text(s: str) -> str:
    s = unicodedata.normalize('NFKC', str(s))
    s = s.replace('\u200b', '').replace('\ufeff', '')
    return ' '.join(s.split()).casefold()


def sha(s: str) -> str:
    return hashlib.sha256(s.encode('utf-8')).hexdigest()


def main():
    rows = []
    # Stream the official CSV: only TRAIN rows are retained/parsed.
    with open(TRAIN_ONLY if TRAIN_ONLY.exists() else SRC, newline='', encoding='utf-8') as fh:
        for r in csv.DictReader(fh):
            if r['split'].strip().lower() != 'train':
                continue
            rows.append({'id': r['id'], 'text': r['text'],
                         'V': float(r['V']), 'A': float(r['A']), 'D': float(r['D'])})
    tr = pd.DataFrame(rows)
    tr['nid'] = tr['id'].astype(str)
    tr['ntext'] = tr['text'].map(norm_text)
    tr['thash'] = tr['ntext'].map(sha)
    dev = pd.read_parquet(DEV, columns=['id', 'text'])
    dev['ntext'] = dev['text'].map(norm_text)
    dev['thash'] = dev['ntext'].map(sha)

    report = {
        'source': 'JULIELab/EmoBank emobank.csv',
        'source_commit': '248ce2a43e165a66d31aeaed83cff9641d6654e0',
        'source_csv_sha256': '6d9dead0323aba602f8e4dc3d23930dbcf81810005299abcfac1480e9fa6450f',
        'train_rows': int(len(tr)),
        'train_unique_ids': int(tr['nid'].nunique()),
        'dev_rows': int(len(dev)),
        'missing_text': int(tr['text'].isna().sum()),
        'blank_text': int(tr['text'].astype(str).str.strip().eq('').sum()),
        'label_ranges': {k: [float(tr[k].min()), float(tr[k].max())] for k in LABELS},
        'label_finite': bool(np.isfinite(tr[list(LABELS)].to_numpy()).all()),
        'normalization': 'y_norm=(y-1)/4',
        'computed_norm_ranges': {k: [float(((tr[k] - 1) / 4).min()), float(((tr[k] - 1) / 4).max())]
                                 for k in LABELS},
    }
    # exact raw duplicates (outer whitespace stripped)
    raw = tr['text'].astype(str).str.strip()
    report['exact_duplicate_rows'] = int(len(raw) - raw.nunique())
    report['exact_duplicate_groups'] = int((raw.value_counts() > 1).sum())

    groups = defaultdict(list)
    for i, h in enumerate(tr['thash']):
        groups[h].append(i)
    dup = {h: idx for h, idx in groups.items() if len(idx) > 1}
    conflict = {}
    for h, idx in dup.items():
        labs = {tuple(round(float(x), 6) for x in tr.loc[i, list(LABELS)]) for i in idx}
        if len(labs) > 1:
            conflict[h] = idx
    report['normalized_unique_texts'] = int(len(groups))
    report['normalized_duplicate_groups'] = int(len(dup))
    report['normalized_duplicate_rows'] = int(sum(len(v) for v in dup.values()))
    report['conflict_duplicate_groups'] = int(len(conflict))
    report['conflict_duplicate_rows'] = int(sum(len(v) for v in conflict.values()))

    # dev text overlap (id/text only; labels never read)
    dev_h = set(dev['thash'])
    train_h = set(groups)
    overlap_h = dev_h & train_h
    report['dev_unique_texts'] = int(len(dev_h))
    report['dev_train_text_overlap_groups'] = int(len(overlap_h))
    report['dev_train_text_overlap_train_rows'] = int(sum(len(groups[h]) for h in overlap_h))

    lens = raw.str.len()
    report['text_length'] = {'mean': float(lens.mean()), 'p50': float(lens.quantile(.5)),
                             'p95': float(lens.quantile(.95)), 'max': int(lens.max())}
    # coarse domain prefix (before first underscore / hyphen)
    dom = tr['nid'].str.extract(r'^([^_\-]+)')[0].value_counts()
    report['top_domains'] = {str(k): int(v) for k, v in dom.head(15).items()}

    # duplicate group details (bounded for the asset)
    dup_records = []
    for h in sorted(dup):
        idx = dup[h]
        labs = {tuple(round(float(x), 6) for x in tr.loc[i, list(LABELS)]) for i in idx}
        dup_records.append({'text_sha256': h, 'n': len(idx), 'ids': [tr.loc[i, 'nid'] for i in idx],
                            'label_variants': [list(x) for x in labs]})
    (OUT / 'DUPLICATE_GROUPS.json').write_text(json.dumps({
        'train_rows': len(tr), 'normalized_unique_texts': len(groups),
        'duplicate_groups': dup_records,
        'conflict_text_hashes': sorted(conflict),
    }, indent=2) + '\n')

    (OUT / 'RAW_AUDIT.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
