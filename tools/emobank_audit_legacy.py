#!/usr/bin/env python3
"""Audit the legacy 250/500/1000 budget files and fold manifests (text-level isolation)."""
import csv
import hashlib
import json
import unicodedata
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

A = Path('/root/autodl-tmp/rankup_project')
D = A / 'data/emobank_processed'
SRC = A / 'data/emobank_source/EmoBank/corpus/emobank.csv'
TRAIN_ONLY = A / 'data/emobank_source/EmoBank/corpus/train_only.csv'
OUT = A / 'data/emobank_protocol_v2/audit'
OUT.mkdir(parents=True, exist_ok=True)
LABELS = ('V', 'A', 'D')
BUDGETS = (250, 500, 1000)
SEEDS = (0, 1, 2)


def norm(s):
    s = unicodedata.normalize('NFKC', str(s)).replace('\u200b', '').replace('\ufeff', '')
    return ' '.join(s.split()).casefold()


def th(s):
    return hashlib.sha256(norm(s).encode()).hexdigest()


def main():
    rows = []
    with open(TRAIN_ONLY if TRAIN_ONLY.exists() else SRC, newline='', encoding='utf-8') as fh:
        for r in csv.DictReader(fh):
            if r['split'].strip().lower() == 'train':
                rows.append({'id': r['id'], 'text': r['text']})
    tr = pd.DataFrame(rows)
    text = dict(zip(tr['id'].astype(str), tr['text']))
    h = {i: th(t) for i, t in text.items()}

    report = {'official_train_rows': len(tr), 'budgets': {}, 'u6657': {}, 'folds': {}}
    ids_by_budget = {}
    uls_by_budget = {}
    for b in BUDGETS:
        for s in SEEDS:
            lb = pd.read_parquet(D / f'lb{b}_s{s}/train_lb.parquet')
            ul = pd.read_parquet(D / f'lb{b}_s{s}/train_ulb.parquet')
            lid = set(map(str, lb['id']))
            uid = set(map(str, ul['id']))
            ids_by_budget[(b, s)] = lid
            uls_by_budget[(b, s)] = uid
            lb_h = {h[i] for i in lid}
            ul_h = {h[i] for i in uid}
            rec = {'labeled': len(lb), 'unlabeled': len(ul),
                   'id_overlap': len(lid & uid),
                   'text_overlap_groups': len(lb_h & ul_h),
                   'labeled_texts_in_unlabeled': int(sum(1 for i in lid if h[i] in ul_h)),
                   'missing_from_official_train': len((lid | uid) - set(text)),
                   'union': len(lid | uid),
                   'labels_in_range': bool(lb[list(LABELS)].apply(lambda c: c.between(1, 5).all()).all()),
                   'norm_ok': bool(np.allclose(lb[[f'{k}_norm' for k in LABELS]].to_numpy(),
                                               (lb[list(LABELS)].to_numpy() - 1) / 4, atol=2e-7))}
            report['budgets'].setdefault(f'b{b}', {})[f's{s}'] = rec
    # nested budgets per seed
    nested = {}
    for s in SEEDS:
        nested[f's{s}'] = {'250<=500': ids_by_budget[(250, s)] <= ids_by_budget[(500, s)],
                           '500<=1000': ids_by_budget[(500, s)] <= ids_by_budget[(1000, s)],
                           'unlabeled_shrink': len(uls_by_budget[(250, s)]) >= len(uls_by_budget[(500, s)]) >= len(uls_by_budget[(1000, s)])}
    report['nested'] = nested
    # seed intersections
    seedint = {}
    for b in BUDGETS:
        lab = set.intersection(*[ids_by_budget[(b, s)] for s in SEEDS])
        ul = set.intersection(*[uls_by_budget[(b, s)] for s in SEEDS])
        seedint[f'b{b}'] = {'labeled_intersection': len(lab), 'unlabeled_intersection': len(ul)}
    report['seed_intersections'] = seedint

    # old shared 6657 pool
    u6657 = [str(x) for x in np.load(A / 'm1_v2_assets/u_ids.npy', allow_pickle=True)]
    report['u6657']['n'] = len(u6657)
    for b in BUDGETS:
        rec = {}
        for s in SEEDS:
            uid = uls_by_budget[(b, s)]
            lid = ids_by_budget[(b, s)]
            rec[f's{s}'] = {'present_in_unlabeled': sum(1 for i in u6657 if i in uid),
                            'id_overlap_with_labels': len(set(u6657) & lid)}
        report['u6657'][f'b{b}'] = rec

    # fold isolation audit
    paths = {250: A / 'm1_v2_assets/splits_lb250', 1000: A / 'm1_v2_assets/splits_lb1000',
             500: A / 'm1_v2_assets/splits'}
    for b in BUDGETS:
        rep = []
        for s in SEEDS:
            for f in range(5):
                sp = json.loads((paths[b] / f'B_s{s}_f{f}/split.json').read_text())
                hold = list(map(str, sp['outer_holdout']))
                groups = [list(map(str, g['hold_ids'])) for g in sp['groups']]
                lb = pd.read_parquet(D / f'lb{b}_s{s}/train_lb.parquet')
                lid = set(map(str, lb['id']))
                union_g = set().union(*map(set, groups))
                outer_train = lid - set(hold)
                hold_h = {h[i] for i in hold if i in h}
                # text leakage into full legacy u pool (budget unlabeled) and teacher training
                ul = set(map(str, pd.read_parquet(D / f'lb{b}_s{s}/train_ulb.parquet')['id']))
                ul_h = {h[i] for i in ul if i in h}
                train_h = {h[i] for i in (outer_train - union_g) if i in h}
                rep.append({'unit': f's{s}f{f}',
                            'hold': len(hold),
                            'groups_partition_train': union_g == outer_train,
                            'hold_subset_labels': set(hold) <= lid,
                            'hold_text_in_unlabeled': len(hold_h & ul_h),
                            'hold_text_in_teacher_train': len(hold_h & train_h),
                            'group_hold_text_in_teacher_train': len({h[i] for g in groups for i in g if i in h} & train_h)})
        report['folds'][f'b{b}'] = {
            'n_units': len(rep),
            'units_with_unlabeled_text_overlap': sum(1 for x in rep if x['hold_text_in_unlabeled'] > 0),
            'units_with_teacher_text_overlap': sum(1 for x in rep if x['hold_text_in_teacher_train'] > 0),
            'groups_partition_fail': sum(1 for x in rep if not x['groups_partition_train']),
            'hold_subset_fail': sum(1 for x in rep if not x['hold_subset_labels']),
            'detail': rep}

    (OUT / 'LEGACY_AUDIT.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({k: v for k, v in report.items() if k != 'folds'}, indent=2)[:4000])
    print('\nfold leakage summary:')
    for b in BUDGETS:
        x = report['folds'][f'b{b}']
        print(b, 'units', x['n_units'], 'unlabeled_overlap_units', x['units_with_unlabeled_text_overlap'],
              'teacher_overlap_units', x['units_with_teacher_text_overlap'],
              'partition_fail', x['groups_partition_fail'])


if __name__ == '__main__':
    main()
