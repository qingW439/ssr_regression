# ARCHIVED VERBATIM from /tmp on 2026-12-12.
# It was executed on 2026-12-02 to produce data/emobank_protocol_v2_clean.
# Paths below predate the 01-06 relocation; do not rerun against current data.
import csv
import unicodedata
from collections import defaultdict
from pathlib import Path

import pandas as pd

A = Path('/root/autodl-tmp/rankup_project')
TRAIN = A / 'data/emobank_source/EmoBank/corpus/train_only.csv'
DEV = A / 'data/emobank_processed/dev_gold.parquet'
TEST = A / 'data/emobank_processed/test_gold.parquet'
LAB = ('V', 'A', 'D')


def norm(s):
    s = unicodedata.normalize('NFKC', str(s)).replace('\u200b', '').replace('\ufeff', '')
    return ' '.join(s.split()).casefold()


rows = []
with open(TRAIN, newline='', encoding='utf-8') as fh:
    for r in csv.DictReader(fh):
        if r['split'].strip().lower() != 'train':
            continue
        rows.append({'id': str(r['id']), 'text': r['text'],
                     **{k: float(r[k]) for k in LAB}})
tr = pd.DataFrame(rows)
tr['norm'] = tr['text'].map(norm)
groups = defaultdict(list)
for i, h in enumerate(tr['norm']):
    groups[h].append(i)
conflict = set()
identical_groups = 0
for h, idx in groups.items():
    labs = {tuple(round(float(tr.loc[i, k]), 6) for k in LAB) for i in idx}
    if len(labs) > 1:
        conflict.add(h)
    elif len(idx) > 1:
        identical_groups += 1
dev_h = set(pd.read_parquet(DEV, columns=['text'])['text'].map(norm))
test_h = set(pd.read_parquet(TEST, columns=['text'])['text'].map(norm))
dev_over = set(groups) & dev_h
test_over = set(groups) & test_h
eligible = [h for h in groups if h not in conflict and h not in dev_over and h not in test_over]
print({
    'train_rows': len(tr),
    'unique_norm_texts': len(groups),
    'conflict_groups': len(conflict),
    'conflict_rows': sum(len(groups[h]) for h in conflict),
    'identical_duplicate_groups': identical_groups,
    'dev_overlap_groups': len(dev_over),
    'test_overlap_groups': len(test_over),
    'eligible_unique_groups': len(eligible),
    'unlabeled_needed': 6000,
    'max_labels_after_6000': len(eligible) - 6000,
    'test_overlap_examples': sorted(test_over)[:20],
})
