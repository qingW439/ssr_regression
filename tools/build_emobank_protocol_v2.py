#!/usr/bin/env python3
"""Build the frozen EmoBank protocol v2 from the official TRAIN split.

Rules (fixed before seeing any model result):
- official TRAIN only (8062 rows); DEV used only for text-overlap exclusion, TEST never read;
- normalized-text groups (NFKC, whitespace collapse, casefold);
- drop groups with conflicting VAD labels;
- drop groups whose text occurs in DEV (text isolation);
- 6000 common unlabeled texts sampled once with a fixed RNG seed;
- remaining groups form the labeled candidate pool; per-seed permutation, nested 250/500/1000;
- 5-fold outer manifests and 4-group inner teacher splits, frozen and hashed.
"""
import csv
import hashlib
import json
import unicodedata
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

A = Path('/root/autodl-tmp/rankup_project')
SRC = A / 'data/emobank_source/EmoBank/corpus/emobank.csv'
TRAIN_ONLY = A / 'data/emobank_source/EmoBank/corpus/train_only.csv'
DEV = A / 'data/emobank_processed/dev_gold.parquet'
OUT = Path(__import__('os').environ.get('EMOBANK_V2_OUT', str(A / 'data/emobank_protocol_v2')))
LABELS = ('V', 'A', 'D')
BUDGETS = (250, 500, 1000)
SEEDS = (0, 1, 2)
N_UNLABELED = 6000
UNLABELED_SEED = 20261201
SPLIT_SEED = 20261201


def norm(s):
    s = unicodedata.normalize('NFKC', str(s)).replace('\u200b', '').replace('\ufeff', '')
    return ' '.join(s.split()).casefold()


def th(s):
    return hashlib.sha256(norm(s).encode('utf-8')).hexdigest()


def sha_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for c in iter(lambda: f.read(1 << 20), b''):
            h.update(c)
    return h.hexdigest()


def sha_ids(ids):
    h = hashlib.sha256()
    for i in ids:
        h.update(str(i).encode() + b'\n')
    return h.hexdigest()


def main():
    if (OUT / 'DATASET_MANIFEST.json').exists() and not __import__('os').environ.get('EMOBANK_V2_ALLOW_REBUILD'):
        raise SystemExit(f'{OUT} is frozen; rebuild only into a temporary EMOBANK_V2_OUT')
    OUT.mkdir(parents=True, exist_ok=True)
    for sub in ('labeled', 'folds', 'private'):
        (OUT / sub).mkdir(exist_ok=True)
    rows = []
    with open(TRAIN_ONLY if TRAIN_ONLY.exists() else SRC, newline='', encoding='utf-8') as fh:
        for r in csv.DictReader(fh):
            if r['split'].strip().lower() != 'train':
                continue
            rows.append({'id': str(r['id']), 'text': r['text'],
                         'V': float(r['V']), 'A': float(r['A']), 'D': float(r['D'])})
    tr = pd.DataFrame(rows)
    tr['thash'] = tr['text'].map(th)
    dev = pd.read_parquet(DEV, columns=['id', 'text'])
    dev_h = set(dev['text'].map(th))

    tgroups = defaultdict(list)
    for i, h in enumerate(tr['thash']):
        tgroups[h].append(i)
    conflict = set()
    for h, idx in tgroups.items():
        labs = {tuple(round(float(x), 6) for x in tr.loc[i, list(LABELS)]) for i in idx}
        if len(labs) > 1:
            conflict.add(h)
    dev_overlap = set(tgroups) & dev_h
    eligible = [h for h in tgroups if h not in conflict and h not in dev_overlap]
    eligible.sort()
    dup_records = []
    for h in sorted(tgroups):
        idx = tgroups[h]
        if len(idx) < 2:
            continue
        labs = {tuple(round(float(x), 6) for x in tr.loc[i, list(LABELS)]) for i in idx}
        dup_records.append({'text_sha256': h, 'n': len(idx),
                            'ids': [tr.loc[i, 'id'] for i in idx],
                            'label_variants': [list(x) for x in labs],
                            'in_dev': h in dev_overlap})
    (OUT / 'DUPLICATE_GROUPS.json').write_text(json.dumps({
        'train_rows': len(tr), 'unique_normalized_texts': len(tgroups),
        'duplicate_groups': dup_records,
        'conflict_text_hashes': sorted(conflict)}, indent=2) + '\n')

    rng = np.random.default_rng(UNLABELED_SEED)
    unlabeled_idx = set(rng.choice(len(eligible), size=min(N_UNLABELED, max(0, len(eligible) - 1000)),
                                   replace=False).tolist())
    unlabeled_h = [eligible[i] for i in sorted(unlabeled_idx)]
    candidate_h = [h for h in eligible if h not in set(unlabeled_h)]
    if len(candidate_h) < 1000:
        raise SystemExit(f'candidate pool too small: {len(candidate_h)}')

    def rep_row(h):
        idx = tgroups[h]
        i = min(idx, key=lambda j: tr.loc[j, 'id'])
        return int(i)

    # unlabeled: representative id + text, sorted by id, no labels
    un_rows = [{'id': tr.loc[rep_row(h), 'id'], 'text': tr.loc[rep_row(h), 'text']} for h in unlabeled_h]
    un = pd.DataFrame(un_rows).sort_values('id').reset_index(drop=True)
    un.to_parquet(OUT / 'unlabeled_pool.parquet', index=False)
    np.save(OUT / 'unlabeled_ids.npy', np.array(un['id'].tolist(), dtype=object))

    # candidate pool: public manifest without labels; private labels file
    cand = []
    for h in candidate_h:
        i = rep_row(h)
        cand.append({'id': tr.loc[i, 'id'], 'text_sha256': h,
                     'group_size': len(tgroups[h]),
                     'text': tr.loc[i, 'text']})
    cand_df = pd.DataFrame(cand).sort_values('id').reset_index(drop=True)
    public = [{'id': r.id, 'text_sha256': r.text_sha256, 'group_size': int(r.group_size)}
              for r in cand_df.itertuples()]
    (OUT / 'labeled_candidate_manifest.json').write_text(json.dumps({
        'n': len(public), 'candidate_ids_sha256': sha_ids([x['id'] for x in public]),
        'note': 'labels are intentionally absent; only the benchmark builder may read private/candidate_labels.parquet',
        'candidates': public}, indent=2) + '\n')
    priv = tr.loc[[rep_row(h) for h in candidate_h], ['id', 'text', *LABELS]].copy()
    for k in LABELS:
        priv[f'{k}_norm'] = ((priv[k] - 1) / 4).astype('float32')
    priv = priv.sort_values('id').reset_index(drop=True)
    priv.to_parquet(OUT / 'private/candidate_labels.parquet', index=False)

    # per-seed nested labeled sets + folds
    manifest = {'version': 'v2', 'n_unlabeled': len(un), 'n_candidates': len(cand_df),
                'source_commit': '248ce2a43e165a66d31aeaed83cff9641d6654e0',
                'source_csv_sha256': '6d9dead0323aba602f8e4dc3d23930dbcf81810005299abcfac1480e9fa6450f',
                'train_only_csv_sha256': sha_file(TRAIN_ONLY) if TRAIN_ONLY.exists() else '',
                'unlabeled_seed': UNLABELED_SEED, 'split_seed': SPLIT_SEED,
                'seeds': {}, 'budgets': list(BUDGETS)}
    for s in SEEDS:
        order = np.random.default_rng(SPLIT_SEED + s).permutation(len(cand_df))
        seed_order = cand_df.iloc[order]['id'].tolist()
        manifest['seeds'][str(s)] = {'order_sha256': sha_ids(seed_order),
                                     'first_1000_sha256': sha_ids(seed_order[:1000])}
        for b in BUDGETS:
            ids = seed_order[:b]
            lab = priv[priv['id'].isin(ids)].copy()
            lab['split'] = 'train'
            lab = lab[['id', 'split', 'text', *LABELS, *(f'{k}_norm' for k in LABELS)]]
            lab = lab.sort_values('id').reset_index(drop=True)
            lab.to_parquet(OUT / 'labeled' / f'lb{b}_s{s}.parquet', index=False)
            vbin = pd.qcut(lab['V'], 4, labels=False, duplicates='drop').astype(int).to_numpy()
            skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SPLIT_SEED + s)
            folds = [[] for _ in range(5)]
            for k, (_, hold) in enumerate(skf.split(np.zeros(len(lab)), vbin)):
                folds[k] = lab.iloc[hold]['id'].tolist()
            fm = {'phase': 'v2', 'seed': s, 'budget': b, 'n': b, 'n_folds': 5,
                  'stratify': 'V quartile', 'fold_ids': {str(k): folds[k] for k in range(5)},
                  'fold_sha256': {str(k): sha_ids(folds[k]) for k in range(5)},
                  'all_ids_sha256': sha_ids(sorted(lab['id'].tolist()))}
            fdir = OUT / 'folds' / f'b{b}_s{s}'
            fdir.mkdir(parents=True, exist_ok=True)
            (fdir / 'fold_manifest.json').write_text(json.dumps(fm, indent=2) + '\n')
            hold_all = set()
            for f in range(5):
                hold = set(folds[f])
                hold_all |= hold
                pool = lab[~lab['id'].isin(hold)].reset_index(drop=True)
                vb = pd.qcut(pool['V'], 4, labels=False, duplicates='drop').astype(int).to_numpy()
                skf4 = StratifiedKFold(n_splits=4, shuffle=True, random_state=SPLIT_SEED + 100 * s + f)
                groups = [{'hold_ids': pool.iloc[g]['id'].tolist()} for _, g in skf4.split(np.zeros(len(pool)), vb)]
                flatg = [i for g in groups for i in g['hold_ids']]
                assert len(flatg) == len(set(flatg)) == len(pool)
                split = {'phase': 'v2', 'seed': s, 'budget': b, 'fold': f,
                         'outer_holdout': sorted(hold), 'query_ids': [], 'groups': groups}
                sd = fdir / f'B_s{s}_f{f}'
                sd.mkdir(exist_ok=True)
                (sd / 'split.json').write_text(json.dumps(split, indent=2) + '\n')
            assert hold_all == set(lab['id'])

    cleaning = {
        'official_train_rows': len(tr),
        'unique_normalized_texts': len(tgroups),
        'conflict_groups_removed': len(conflict),
        'conflict_rows_removed': int(sum(len(tgroups[h]) for h in conflict)),
        'dev_text_overlap_groups_removed': len(dev_overlap - conflict),
        'eligible_groups': len(eligible),
        'unlabeled_target': N_UNLABELED,
        'unlabeled_actual': len(un),
        'candidate_pool': len(cand_df),
        'duplicate_groups_total': int(sum(1 for h in tgroups if len(tgroups[h]) > 1)),
        'dev_rows': len(dev),
        'test_access': 'NONE (no TEST row read, no TEST file parsed)',
    }
    (OUT / 'CLEANING_REPORT.json').write_text(json.dumps(cleaning, indent=2) + '\n')
    # file hashes
    files = sorted([p for p in OUT.rglob('*') if p.is_file()
                    and p.name not in ('DATASET_MANIFEST.json', 'HASHES.json')
                    and not str(p.relative_to(OUT)).startswith('audit/')])
    hashes = {str(p.relative_to(OUT)): {'sha256': sha_file(p), 'bytes': p.stat().st_size} for p in files}
    (OUT / 'HASHES.json').write_text(json.dumps(hashes, indent=2) + '\n')
    manifest['cleaning'] = cleaning
    manifest['hashes'] = hashes
    manifest['unlabeled_ids_sha256'] = sha_ids(un['id'].tolist())
    manifest['unlabeled_text_sha256'] = sha_ids(un['text'].map(th).tolist())
    (OUT / 'DATASET_MANIFEST.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps(cleaning, indent=2))
    print('unlabeled', len(un), 'candidates', len(cand_df))


if __name__ == '__main__':
    main()
