# ARCHIVED VERBATIM from /tmp on 2026-12-12.
# It was executed on 2026-12-02 to produce data/emobank_protocol_v2_clean.
# Paths below predate the 01-06 relocation; do not rerun against current data.
#!/usr/bin/env python3
"""Build the final clean EmoBank protocol from the official TRAIN split.

Rules:
- official TRAIN only; DEV/TEST are read for ID+text only.
- exact normalized-text groups (NFKC -> remove zero-width -> collapse space -> casefold).
- drop whole groups with conflicting V/A/D labels.
- keep one deterministic representative for identical-label duplicate groups.
- drop TRAIN groups whose normalized text occurs in DEV or TEST.
- sample exactly 6000 common unlabeled texts with fixed seed 20261201.
- remaining groups form the labeled candidate pool; per-seed nested 250/500/1000.
- outer V-quartile 5-fold random_state=20261201+seed;
  teacher 4-group random_state=20261201+100*seed+fold.
- TEST labels are never read.
"""
import csv
import hashlib
import json
import os
import unicodedata
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

A = Path('/root/autodl-tmp/rankup_project')
TRAIN_ONLY = A / 'data/emobank_source/EmoBank/corpus/train_only.csv'
SRC = A / 'data/emobank_source/EmoBank/corpus/emobank.csv'
DEV = A / 'data/emobank_processed/dev_gold.parquet'
TEST = A / 'data/emobank_processed/test_gold.parquet'
OUT = A / 'data/emobank_protocol_v2_clean'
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


def sha_texts(texts):
    h = hashlib.sha256()
    for t in texts:
        h.update(norm(t).encode('utf-8') + b'\n')
    return h.hexdigest()


def main():
    if OUT.exists() and any(OUT.iterdir()):
        raise SystemExit(f'refusing to overwrite existing clean protocol: {OUT}')
    OUT.mkdir(parents=True, exist_ok=True)
    for sub in ('labeled', 'folds', 'private', 'audit'):
        (OUT / sub).mkdir(exist_ok=True)
    rows = []
    with open(TRAIN_ONLY if TRAIN_ONLY.exists() else SRC, newline='', encoding='utf-8') as fh:
        for r in csv.DictReader(fh):
            if r['split'].strip().lower() != 'train':
                continue
            rows.append({'id': str(r['id']), 'text': r['text'],
                         **{k: float(r[k]) for k in LABELS}})
    tr = pd.DataFrame(rows)
    tr['th'] = tr['text'].map(th)
    dev = pd.read_parquet(DEV, columns=['id', 'text'])
    test = pd.read_parquet(TEST, columns=['id', 'text'])  # text only; labels never read
    dev_h = set(dev['text'].map(th))
    test_h = set(test['text'].map(th))
    groups = defaultdict(list)
    for i, h in enumerate(tr['th']):
        groups[h].append(i)
    conflict = set()
    identical = set()
    dup_records = []
    for h, idx in groups.items():
        labs = {tuple(round(float(tr.loc[i, k]), 6) for k in LABELS) for i in idx}
        if len(labs) > 1:
            conflict.add(h)
        elif len(idx) > 1:
            identical.add(h)
        if len(idx) > 1 or h in dev_h or h in test_h:
            dup_records.append({
                'text_sha256': h,
                'text': tr.loc[idx[0], 'text'],
                'n': len(idx),
                'ids': [tr.loc[i, 'id'] for i in idx],
                'label_variants': [list(x) for x in labs],
                'label_conflict': h in conflict,
                'in_dev': h in dev_h,
                'in_test': h in test_h,
            })
    dev_over = set(groups) & dev_h
    test_over = set(groups) & test_h
    eligible = [h for h in groups if h not in conflict and h not in dev_over and h not in test_over]
    # Deterministic representative: smallest ID in the group.
    def rep_row(h):
        return min(groups[h], key=lambda j: tr.loc[j, 'id'])

    eligible_rows = sorted((rep_row(h) for h in eligible), key=lambda j: tr.loc[j, 'id'])
    rng = np.random.default_rng(UNLABELED_SEED)
    un_idx = set(rng.choice(len(eligible_rows), size=N_UNLABELED, replace=False).tolist())
    un_rows = [eligible_rows[i] for i in sorted(un_idx)]
    un = tr.loc[un_rows, ['id', 'text']].copy()
    un['id'] = un['id'].astype(str)
    un = un.sort_values('id').reset_index(drop=True)
    un.to_parquet(OUT / 'unlabeled_pool.parquet', index=False)
    np.save(OUT / 'unlabeled_ids.npy', np.array(un['id'].tolist(), dtype=object))
    cand_rows = [i for i in eligible_rows if i not in set(un_rows)]
    priv = tr.loc[cand_rows, ['id', 'text', *LABELS]].copy()
    priv['id'] = priv['id'].astype(str)
    for k in LABELS:
        priv[f'{k}_norm'] = ((priv[k] - 1) / 4).astype('float32')
    priv = priv.sort_values('id').reset_index(drop=True)
    priv.to_parquet(OUT / 'private/candidate_labels.parquet', index=False)
    cand_df = priv[['id', 'text']].copy()
    cand_df['text_sha256'] = cand_df['text'].map(th)
    public = [{'id': r.id, 'text_sha256': r.text_sha256,
               'group_size': len(groups[r.text_sha256])}
              for r in cand_df.itertuples()]
    (OUT / 'labeled_candidate_manifest.json').write_text(json.dumps({
        'n': len(public), 'candidate_ids_sha256': sha_ids([x['id'] for x in public]),
        'note': 'labels are absent; only the benchmark builder reads private/candidate_labels.parquet',
        'candidates': public}, indent=2) + '\n')

    manifest = {
        'version': 'clean_v1_20261202', 'protocol': 'clean_v1',
        'source': str(TRAIN_ONLY if TRAIN_ONLY.exists() else SRC),
        'source_csv_sha256': sha_file(TRAIN_ONLY if TRAIN_ONLY.exists() else SRC),
        'dev_source_sha256': sha_file(DEV), 'test_source_sha256': sha_file(TEST),
        'official_counts': {'train': len(tr), 'dev': len(dev), 'test': len(test)},
        'n_unlabeled': len(un), 'n_candidates': len(priv), 'n_eligible_groups': len(eligible),
        'unlabeled_seed': UNLABELED_SEED, 'split_seed': SPLIT_SEED,
        'seeds': {}, 'budgets': list(BUDGETS), 'n_folds': 5, 'teachers_per_fold': 4,
        'test_labels_read': False,
    }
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
            fm = {'phase': 'clean_v1', 'seed': s, 'budget': b, 'n': b, 'n_folds': 5,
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
                skf4 = StratifiedKFold(n_splits=4, shuffle=True,
                                       random_state=SPLIT_SEED + 100 * s + f)
                groups4 = [{'hold_ids': pool.iloc[g]['id'].tolist()}
                           for _, g in skf4.split(np.zeros(len(pool)), vb)]
                flat = [i for g in groups4 for i in g['hold_ids']]
                assert len(flat) == len(set(flat)) == len(pool)
                split = {'phase': 'clean_v1', 'seed': s, 'budget': b, 'fold': f,
                         'outer_holdout': sorted(hold), 'query_ids': [],
                         'groups': groups4}
                sd = fdir / f'B_s{s}_f{f}'
                sd.mkdir(exist_ok=True)
                (sd / 'split.json').write_text(json.dumps(split, indent=2) + '\n')
            assert hold_all == set(lab['id'])

    cleaning = {
        'official_train_rows': len(tr),
        'unique_normalized_texts': len(groups),
        'conflict_groups_removed': len(conflict),
        'conflict_rows_removed': int(sum(len(groups[h]) for h in conflict)),
        'identical_label_duplicate_groups': len(identical),
        'identical_label_duplicate_rows_collapsed': int(sum(len(groups[h]) - 1 for h in identical)),
        'dev_text_overlap_groups_removed': len(dev_over - conflict),
        'test_text_overlap_groups_removed': len(test_over - conflict),
        'dev_text_overlap_ids': [tr.loc[i, 'id'] for h in sorted(dev_over) for i in groups[h]],
        'test_text_overlap_ids': [tr.loc[i, 'id'] for h in sorted(test_over) for i in groups[h]],
        'eligible_groups': len(eligible),
        'unlabeled_target': N_UNLABELED, 'unlabeled_actual': len(un),
        'candidate_pool': len(priv),
        'dev_rows': len(dev), 'test_rows': len(test),
        'test_access': 'ID and text only; TEST labels never read',
    }
    (OUT / 'CLEANING_REPORT.json').write_text(json.dumps(cleaning, indent=2) + '\n')
    (OUT / 'DUPLICATE_GROUPS.json').write_text(json.dumps({
        'train_rows': len(tr), 'unique_normalized_texts': len(groups),
        'duplicate_groups_total': len(dup_records), 'groups': dup_records}, indent=2) + '\n')
    protocol = {
        'name': 'clean_v1_20261202', 'source': 'official EmoBank TRAIN/DEV/TEST',
        'normalization': 'NFKC -> remove zero-width -> collapse whitespace -> casefold',
        'budgets': list(BUDGETS), 'seeds': list(SEEDS), 'folds': 5,
        'teacher_groups': 4, 'unlabeled_count': len(un), 'candidate_count': len(priv),
        'unlabeled_seed': UNLABELED_SEED,
        'outer_fold_random_state': '20261201 + seed',
        'teacher_group_random_state': '20261201 + 100*seed + fold',
        'stratify': 'V quartile',
        'nested': '250 subset 500 subset 1000 per seed',
        'test_labels_read': False,
    }
    (OUT / 'PROTOCOL.json').write_text(json.dumps(protocol, indent=2) + '\n')

    # Acceptance tests
    lb_ids = set()
    for b in BUDGETS:
        for s in SEEDS:
            lb = pd.read_parquet(OUT / 'labeled' / f'lb{b}_s{s}.parquet')
            lb_ids |= set(lb['id'])
    un_ids = set(un['id'])
    un_texts = set(un['text'].map(norm))
    lb_texts = set(priv['text'].map(norm))
    dev_texts = set(dev['text'].map(norm))
    test_texts = set(test['text'].map(norm))
    nested_ok = True
    for s in SEEDS:
        for a, b in ((250, 500), (500, 1000)):
            ia = set(pd.read_parquet(OUT / 'labeled' / f'lb{a}_s{s}.parquet')['id'])
            ib = set(pd.read_parquet(OUT / 'labeled' / f'lb{b}_s{s}.parquet')['id'])
            nested_ok &= ia < ib
    folds_ok = True
    for b in BUDGETS:
        for s in SEEDS:
            fm = json.loads((OUT / 'folds' / f'b{b}_s{s}' / 'fold_manifest.json').read_text())
            allf = [i for k in fm['fold_ids'] for i in fm['fold_ids'][k]]
            folds_ok &= len(allf) == b and len(set(allf)) == b
    tests = {
        'official_train_8062': len(tr) == 8062,
        'official_dev_1000': len(dev) == 1000,
        'official_test_1000': len(test) == 1000,
        'unlabeled_6000': len(un) == 6000,
        'unlabeled_ids_unique': len(un_ids) == len(un),
        'unlabeled_order_matches_npy': list(un['id']) == [str(x) for x in np.load(OUT / 'unlabeled_ids.npy', allow_pickle=True)],
        'candidate_pool_at_least_1000': len(priv) >= 1000,
        'label_unlabeled_id_disjoint': not (lb_ids & un_ids),
        'label_unlabeled_text_disjoint': not (lb_texts & un_texts),
        'dev_train_text_disjoint': not (dev_texts & (un_texts | lb_texts)),
        'test_train_text_disjoint': not (test_texts & (un_texts | lb_texts)),
        'budgets_nested_per_seed': nested_ok,
        'folds_partition_each_budget': folds_ok,
        'same_unlabeled_pool_all_budgets': len(un_ids) == 6000,
    }
    tests['PASS'] = all(tests.values())
    (OUT / 'ACCEPTANCE_TESTS.json').write_text(json.dumps(tests, indent=2) + '\n')
    # Hashes of frozen files (excluding hash/manifest themselves)
    files = sorted(p for p in OUT.rglob('*') if p.is_file()
                   and p.name not in ('HASHES.json', 'DATASET_MANIFEST.json'))
    hashes = {str(p.relative_to(OUT)): {'sha256': sha_file(p), 'bytes': p.stat().st_size}
              for p in files}
    (OUT / 'HASHES.json').write_text(json.dumps(hashes, indent=2) + '\n')
    manifest['cleaning'] = cleaning
    manifest['acceptance'] = tests
    manifest['hashes'] = hashes
    manifest['unlabeled_ids_sha256'] = sha_ids(un['id'].tolist())
    manifest['unlabeled_text_sha256'] = sha_texts(un['text'].tolist())
    (OUT / 'DATASET_MANIFEST.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps({'cleaning': cleaning, 'tests': tests,
                      'unlabeled': len(un), 'candidates': len(priv)}, indent=2))
    return 0 if tests['PASS'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
