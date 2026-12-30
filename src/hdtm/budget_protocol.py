#!/usr/bin/env python3
"""Clean-protocol BudgetProtocol: identical interface to V1, clean paths only.

The V1 model/training code is unchanged.  Only data and output roots change:
  data/emobank_protocol_v2_clean
  m1_clean_final/formal/lb{budget}/init-uvr_clean/target-gauss
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

SUPPORTED_BUDGETS = (250, 500, 1000)
TEACHERS_PER_FOLD = 4
PCE_BATCH_SIZE = 16
PROTOCOL_PHASE = 'clean_v1'


class ProtocolError(RuntimeError):
    pass


def _ids(values):
    return [str(x) for x in values]


def _sha256_list(values):
    h = hashlib.sha256()
    for value in values:
        h.update(str(value).encode('utf-8'))
        h.update(b'\n')
    return h.hexdigest()


def _sha256_file(path: Path):
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


class BudgetProtocol:
    def __init__(self, budget: int = 500, seed: int = 0, fold: int = 0,
                 root: str | Path | None = None, init: str = 'uvr_clean'):
        if budget not in SUPPORTED_BUDGETS:
            raise ValueError(f'budget must be one of {SUPPORTED_BUDGETS}, got {budget}')
        if seed not in (0, 1, 2):
            raise ValueError(f'seed must be 0/1/2, got {seed}')
        if not 0 <= fold <= 4:
            raise ValueError(f'fold must be 0..4, got {fold}')
        self.budget = int(budget)
        self.seed = int(seed)
        self.fold = int(fold)
        self.init_kind = init
        self.root = Path(root or os.environ.get('SSR_ASSETS', './assets'))
        ita = self.root.resolve().name == '02_EmoITA'
        if ita and budget != 500:
            raise ProtocolError('Only the frozen EmoITA 500 protocol is supported')
        self.clean = self.root / ('data/emoita_clean' if ita else 'data/emobank_protocol_v2_clean')
        self.unit = (self.root / ('experiments/formal' if ita else 'm1_clean_final/formal') / f'lb{self.budget}'
                     / f'init-{self.init_kind}' / 'target-gauss')
        self.label_path = self.clean / 'labeled' / f'lb{self.budget}_s{self.seed}.parquet'
        self.ulb_path = self.clean / 'unlabeled_pool.parquet'
        self.u_ids_path = self.clean / 'unlabeled_ids.npy'
        self.manifest_path = self.clean / 'folds' / f'b{self.budget}_s{self.seed}' / 'fold_manifest.json'
        self.split_path = (self.clean / 'folds' / f'b{self.budget}_s{self.seed}'
                           / f'B_s{self.seed}_f{self.fold}' / 'split.json')
        self.teacher_dir = self.root / 'teachers' / f'lb{budget}' if ita else self.unit / 'teachers'
        self.fused_dir = self.root / 'fused' / f'lb{budget}' if ita else self.unit / 'fused'
        self.pretrain_dir = self.unit / 'pretrain'
        self.student_root = self.unit / 'students'
        self.target_dir = self.unit / 'targets'
        self.phase = PROTOCOL_PHASE
        self._labels = None
        self._ulb = None
        self._u_ids = None
        self._manifest = None
        self._split = None

    def load_labels(self) -> pd.DataFrame:
        if self._labels is None:
            if self.clean.name == 'emoita_clean':
                if __package__:
                    from .emoita_reader import read_gold
                else:
                    from emoita_reader import read_gold
            else:
                from semilearn.datasets.nlp_datasets.emobank import read_gold
            if not self.label_path.is_file():
                raise ProtocolError(f'missing labels: {self.label_path}')
            self._labels = read_gold(self.label_path, expected_n=self.budget)
        return self._labels

    def load_ulb(self) -> pd.DataFrame:
        if self._ulb is None:
            if self.clean.name == 'emoita_clean':
                if __package__:
                    from .emoita_reader import read_unlabeled
                else:
                    from emoita_reader import read_unlabeled
            else:
                from semilearn.datasets.nlp_datasets.emobank import read_unlabeled
            if not self.ulb_path.is_file():
                raise ProtocolError(f'missing unlabeled parquet: {self.ulb_path}')
            self._ulb = read_unlabeled(self.ulb_path, labeled_ids=set(self.load_labels()['id']))
        return self._ulb

    def load_manifest(self) -> dict:
        if self._manifest is None:
            if not self.manifest_path.is_file():
                raise ProtocolError(f'missing fold manifest: {self.manifest_path}')
            self._manifest = json.loads(self.manifest_path.read_text())
            if int(self._manifest.get('n', -1)) != self.budget:
                raise ProtocolError(f'manifest n={self._manifest.get("n")} != {self.budget}')
        return self._manifest

    def outer_hold_ids(self):
        return _ids(self.load_manifest()['fold_ids'][str(self.fold)])

    def load_split(self) -> dict:
        if self._split is None:
            if not self.split_path.is_file():
                raise ProtocolError(f'missing teacher split: {self.split_path}')
            split = json.loads(self.split_path.read_text())
            if split.get('phase') != self.phase:
                raise ProtocolError(f'split phase {split.get("phase")!r} != {self.phase!r}')
            if int(split.get('seed', -1)) != self.seed or int(split.get('fold', -1)) != self.fold:
                raise ProtocolError('split seed/fold mismatch')
            self._split = split
        return self._split

    def load_u_ids(self):
        if self._u_ids is None:
            if not self.u_ids_path.is_file():
                raise ProtocolError(f'missing unlabeled ID list: {self.u_ids_path}')
            u_ids = _ids(np.load(self.u_ids_path, allow_pickle=True))
            if len(set(u_ids)) != len(u_ids):
                raise ProtocolError('duplicate unlabeled IDs')
            self._u_ids = u_ids
        return self._u_ids

    def load_unlabeled(self):
        u_ids = self.load_u_ids()
        ulb = self.load_ulb().set_index('id')
        missing = [i for i in u_ids if i not in ulb.index]
        if missing:
            raise ProtocolError(f'{len(missing)} unlabeled IDs absent: {missing[:3]}')
        texts = [ulb.at[i, 'text'] for i in u_ids]
        if not all(isinstance(t, str) for t in texts):
            raise ProtocolError('non-string unlabeled text')
        return u_ids, texts

    def student_unit(self):
        lb = self.load_labels()
        hold = set(self.outer_hold_ids())
        tr = lb[~lb['id'].isin(hold)].reset_index(drop=True)
        ho = lb[lb['id'].isin(hold)].reset_index(drop=True)
        if len(ho) != len(hold):
            raise ProtocolError(f'holdout rows {len(ho)} != manifest {len(hold)}')
        return tr, ho

    def teacher_unit(self, j: int, lb=None, split=None):
        if j not in range(TEACHERS_PER_FOLD):
            raise ValueError('teacher index must be 0..3')
        lb = self.load_labels() if lb is None else lb
        split = self.load_split() if split is None else split
        if len(split['groups']) != TEACHERS_PER_FOLD:
            raise ProtocolError('expected 4 teacher groups')
        group_hold = set(_ids(split['groups'][j]['hold_ids']))
        outer = set(_ids(split['outer_holdout']))
        query = set(_ids(split.get('query_ids', [])))
        hold = outer | query | group_hold
        tr = lb[~lb['id'].isin(hold)].reset_index(drop=True)
        ho = lb[lb['id'].isin(group_hold)].reset_index(drop=True)
        q = lb[lb['id'].isin(query)].reset_index(drop=True)
        return tr, ho, q

    def n_unlabeled(self):
        return len(self.load_u_ids())

    def pce_steps(self, batch_size=PCE_BATCH_SIZE, epochs=1):
        return epochs * ((self.n_unlabeled() + batch_size - 1) // batch_size)

    def teacher_path(self, j: int):
        return self.teacher_dir / f'B_s{self.seed}_f{self.fold}_j{j}.npz'

    def fused_path(self):
        return self.fused_dir / f'B_s{self.seed}_f{self.fold}.npz'

    def pretrain_path(self, tag: str = 'pce'):
        return self.pretrain_dir / f'{tag}_s{self.seed}_f{self.fold}.pth'

    def student_dir(self, arm: str):
        return self.student_root / f'{arm}_s{self.seed}_f{self.fold}'

    def hu_target_path(self):
        return self.target_dir / f'hu_targets_s{self.seed}_f{self.fold}.npz'

    def u_ids_sha256(self):
        return _sha256_list(self.load_u_ids())

    def validate(self):
        lb = self.load_labels()
        ulb = self.load_ulb()
        man = self.load_manifest()
        split = self.load_split()
        u_ids, u_texts = self.load_unlabeled()
        label_ids = _ids(lb['id'])
        if len(label_ids) != self.budget or len(set(label_ids)) != self.budget:
            raise ProtocolError('label count/uniqueness')
        if set(man['fold_ids'][str(self.fold)]) != set(_ids(split['outer_holdout'])):
            raise ProtocolError('manifest fold_ids != split.outer_holdout')
        outer = set(_ids(split['outer_holdout']))
        groups = [set(_ids(g['hold_ids'])) for g in split['groups']]
        if outer | set().union(*groups) != set(label_ids):
            raise ProtocolError('outer + teacher groups do not cover labels')
        if set().union(*groups) != set(label_ids) - outer:
            raise ProtocolError('teacher groups do not partition outer train')
        for a in range(len(groups)):
            for b in range(a + 1, len(groups)):
                if groups[a] & groups[b]:
                    raise ProtocolError('teacher group overlap')
        if set(u_ids) & set(label_ids):
            raise ProtocolError('unlabeled intersects labels')
        if set(u_ids) & outer:
            raise ProtocolError('unlabeled intersects outer holdout')
        if not set(u_ids) <= set(_ids(ulb['id'])):
            raise ProtocolError('unlabeled pool not subset')
        return {'budget': self.budget, 'seed': self.seed, 'fold': self.fold,
                'n_labels': len(label_ids), 'n_outer': len(outer),
                'n_unlabeled': len(u_ids), 'n_teacher_train': len(self.teacher_unit(0)[0]),
                'n_teacher_hold': len(self.teacher_unit(0)[1]),
                'n_student_train': len(self.student_unit()[0]),
                'n_student_hold': len(self.student_unit()[1]),
                'u_ids_sha256': self.u_ids_sha256(),
                'label_ids_sha256': _sha256_list(label_ids),
                'split_sha256': _sha256_file(self.split_path),
                'manifest_sha256': _sha256_file(self.manifest_path)}
