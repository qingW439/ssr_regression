#!/usr/bin/env python3
"""Unified data protocol for the M1 label-budget experiments.

Every entry point (teacher, fusion, student, P-CE pretraining) resolves its
inputs through :class:`BudgetProtocol` so that ``--budget`` is the only switch
between the frozen 500-label protocol and the frozen 250-label protocol.

The default (``budget=500``) reproduces the historical paths byte-for-byte:

    500 labels   data/emobank_processed/lb500_s{seed}/train_lb.parquet
    500 unlabeled  m1_v2_assets/u_ids.npy  (6657 shared intersection)
    outer folds  Semi-Supervised-Regression-avrrc/outputs/p0{_s1,_s2}/fold_manifest.json
    teacher xfit m1_v2_assets/splits/B_s{seed}_f{fold}/split.json
    teachers     m1_hdt_gate/teachers
    fused        m1_hdt_gate/fused
    P-CE         m1_hdt_gate/pretrain

The 250-label protocol is fully namespaced under ``m1_lb250/`` and reuses the
same 6657 unlabeled IDs *and order* (verified subset of each seed's 7812 pool),
so the only changed variable is the human-label budget:

    250 labels   data/emobank_processed/lb250_s{seed}/train_lb.parquet
    unlabeled    m1_v2_assets/lb250_protocol/u_ids.npy  (copy of the 6657 IDs)
    outer folds  m1_v2_assets/lb250_protocol/p0{_s1,_s2}/fold_manifest.json
    teacher xfit m1_v2_assets/splits_lb250/B_s{seed}_f{fold}/split.json
    teachers     m1_lb250/teachers
    fused        m1_lb250/fused
    P-CE         m1_lb250/pretrain
    students     m1_lb250/students

No method in this module writes to the 500-label namespace.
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


class ProtocolError(RuntimeError):
    """Raised when a protocol input violates a frozen invariant."""


def _ids(values) -> list[str]:
    return [str(x) for x in values]


def _sha256_list(values) -> str:
    h = hashlib.sha256()
    for value in values:
        h.update(str(value).encode('utf-8'))
        h.update(b'\n')
    return h.hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


class BudgetProtocol:
    """Resolve and validate every path needed by one (budget, seed, fold) unit."""

    def __init__(self, budget: int = 500, seed: int = 0, fold: int = 0,
                 root: str | Path | None = None, protocol: str = 'v1',
                 init: str = 'raw', target: str = 'gauss'):
        if budget not in SUPPORTED_BUDGETS:
            raise ValueError(f'budget must be one of {SUPPORTED_BUDGETS}, got {budget}')
        if seed not in (0, 1, 2):
            raise ValueError(f'seed must be 0/1/2, got {seed}')
        if not 0 <= fold <= 4:
            raise ValueError(f'fold must be 0..4, got {fold}')
        if protocol not in ('v1', 'v2'):
            raise ValueError(f'protocol must be v1/v2, got {protocol}')
        self.protocol = protocol
        self.init_kind = init
        self.target = target
        self.budget = int(budget)
        self.seed = int(seed)
        self.fold = int(fold)
        self.root = Path(root or os.environ.get('SSR_ASSETS', '/root/autodl-tmp/rankup_project'))
        self.data = self.root / 'data/emobank_processed'
        self.assets = self.root / 'm1_v2_assets'

        if protocol == 'v2':
            from dataset_protocol_v2 import ProtocolV2
            self.v2 = ProtocolV2(self.budget, self.seed, self.fold, root=self.root / 'data/emobank_protocol_v2',
                                 verify=True)
            self.label_path = self.v2.label_path
            self.ulb_path = self.v2.ulb_path
            self.u_ids_path = self.v2.u_ids_path
            self.manifest_path = self.v2.fold_manifest_path
            self.split_path = self.v2.split_path
            self.teacher_dir = self.v2.teacher_dir(init, target)
            self.fused_dir = self.v2.fused_dir(init, target)
            self.pretrain_dir = self.v2.pretrain_dir(init, target)
            self.student_root = self.v2.student_root(init, target)
            self.unit_dir = self.v2.unit_dir(init, target)
            self.hu_target_path = self.v2.hu_target_path(init, target)
            self.phase = 'v2'
        else:
            self.label_path = self.data / f'lb{self.budget}_s{self.seed}' / 'train_lb.parquet'
            self.ulb_path = self.data / f'lb{self.budget}_s{self.seed}' / 'train_ulb.parquet'

            manifest_root = (self.assets / f'lb{self.budget}_protocol' if self.budget in (250, 1000) else
                             self.root / 'Semi-Supervised-Regression-avrrc/outputs')
            self.manifest_path = manifest_root / ('p0' if self.seed == 0 else f'p0_s{self.seed}') / 'fold_manifest.json'

            if self.budget == 500:
                self.u_ids_path = self.assets / 'u_ids.npy'
                self.split_path = self.assets / f'splits/B_s{self.seed}_f{self.fold}/split.json'
                self.teacher_dir = self.root / 'm1_hdt_gate/teachers'
                self.fused_dir = self.root / 'm1_hdt_gate/fused'
                self.pretrain_dir = self.root / 'm1_hdt_gate/pretrain'
                self.student_root = self.root / 'm1_hdt_runs'
                self.phase = 'B'
            elif self.budget == 250:
                self.u_ids_path = self.assets / 'lb250_protocol/u_ids.npy'
                self.split_path = self.assets / f'splits_lb250/B_s{self.seed}_f{self.fold}/split.json'
                self.teacher_dir = self.root / 'm1_lb250/teachers'
                self.fused_dir = self.root / 'm1_lb250/fused'
                self.pretrain_dir = self.root / 'm1_lb250/pretrain'
                self.student_root = self.root / 'm1_lb250/students'
                self.phase = 'lb250'
            else:
                self.u_ids_path = self.assets / 'lb1000_protocol/u_ids.npy'
                self.split_path = self.assets / f'splits_lb1000/B_s{self.seed}_f{self.fold}/split.json'
                self.teacher_dir = self.root / 'm1_lb1000/teachers'
                self.fused_dir = self.root / 'm1_lb1000/fused'
                self.pretrain_dir = self.root / 'm1_lb1000/pretrain'
                self.student_root = self.root / 'm1_lb1000/students'
                self.phase = 'lb1000'

        self._labels = None
        self._ulb = None
        self._u_ids = None
        self._manifest = None
        self._split = None

    # ------------------------------------------------------------------ loaders
    def load_labels(self) -> pd.DataFrame:
        if self._labels is None:
            from semilearn.datasets.nlp_datasets.emobank import read_gold
            if not self.label_path.is_file():
                raise ProtocolError(f'missing labels: {self.label_path}')
            self._labels = read_gold(self.label_path, expected_n=self.budget)
        return self._labels

    def load_ulb(self) -> pd.DataFrame:
        if self._ulb is None:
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
                raise ProtocolError(
                    f'manifest n={self._manifest.get("n")} != budget {self.budget} ({self.manifest_path})')
        return self._manifest

    def outer_hold_ids(self) -> list[str]:
        man = self.load_manifest()
        return _ids(man['fold_ids'][str(self.fold)])

    def load_split(self) -> dict:
        if self._split is None:
            if not self.split_path.is_file():
                raise ProtocolError(f'missing teacher split: {self.split_path}')
            split = json.loads(self.split_path.read_text())
            if split.get('phase') != self.phase:
                raise ProtocolError(f'split phase {split.get("phase")!r} != {self.phase!r}: {self.split_path}')
            if int(split.get('seed', -1)) != self.seed or int(split.get('fold', -1)) != self.fold:
                raise ProtocolError(f'split seed/fold mismatch: {self.split_path}')
            self._split = split
        return self._split

    def load_u_ids(self) -> list[str]:
        if self._u_ids is None:
            if not self.u_ids_path.is_file():
                hint = '' if self.budget != 250 else ' (run tools/make_lb250_pool.py first)'
                raise ProtocolError(f'missing unlabeled ID list: {self.u_ids_path}{hint}')
            u_ids = _ids(np.load(self.u_ids_path, allow_pickle=True))
            if len(set(u_ids)) != len(u_ids):
                raise ProtocolError(f'duplicate unlabeled IDs in {self.u_ids_path}')
            self._u_ids = u_ids
        return self._u_ids

    def load_unlabeled(self) -> tuple[list[str], list[str]]:
        """Return the canonical unlabeled IDs and their texts, in frozen order."""
        u_ids = self.load_u_ids()
        ulb = self.load_ulb().set_index('id')
        missing = [i for i in u_ids if i not in ulb.index]
        if missing:
            raise ProtocolError(f'{len(missing)} unlabeled IDs absent from {self.ulb_path}: {missing[:3]}')
        texts = [ulb.at[i, 'text'] for i in u_ids]
        if not all(isinstance(t, str) for t in texts):
            raise ProtocolError(f'non-string unlabeled text in {self.ulb_path}')
        return u_ids, texts

    # ------------------------------------------------------------------ units
    def student_unit(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        lb = self.load_labels()
        hold = set(self.outer_hold_ids())
        tr = lb[~lb['id'].isin(hold)].reset_index(drop=True)
        ho = lb[lb['id'].isin(hold)].reset_index(drop=True)
        if len(ho) != len(hold):
            raise ProtocolError(f'holdout rows {len(ho)} != manifest {len(hold)}')
        return tr, ho

    def teacher_unit(self, j: int, lb: pd.DataFrame | None = None,
                     split: dict | None = None) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        if j not in range(TEACHERS_PER_FOLD):
            raise ValueError(f'teacher index must be 0..3, got {j}')
        lb = self.load_labels() if lb is None else lb
        split = self.load_split() if split is None else split
        if len(split['groups']) != TEACHERS_PER_FOLD:
            raise ProtocolError(f'expected {TEACHERS_PER_FOLD} teacher groups, got {len(split["groups"])}')
        group_hold = set(_ids(split['groups'][j]['hold_ids']))
        outer = set(_ids(split['outer_holdout']))
        query = set(_ids(split.get('query_ids', [])))
        hold = outer | query | group_hold
        tr = lb[~lb['id'].isin(hold)].reset_index(drop=True)
        ho = lb[lb['id'].isin(group_hold)].reset_index(drop=True)
        q = lb[lb['id'].isin(query)].reset_index(drop=True)
        return tr, ho, q

    def n_unlabeled(self) -> int:
        return len(self.load_u_ids())

    def pce_steps(self, batch_size: int = PCE_BATCH_SIZE, epochs: int = 1) -> int:
        n = self.n_unlabeled()
        return epochs * ((n + batch_size - 1) // batch_size)

    # ------------------------------------------------------------------ outputs
    def teacher_path(self, j: int) -> Path:
        return self.teacher_dir / f'B_s{self.seed}_f{self.fold}_j{j}.npz'

    def fused_path(self) -> Path:
        return self.fused_dir / f'B_s{self.seed}_f{self.fold}.npz'

    def pretrain_path(self, tag: str = 'pce') -> Path:
        return self.pretrain_dir / f'{tag}_s{self.seed}_f{self.fold}.pth'

    def student_dir(self, arm: str) -> Path:
        return self.student_root / f'{arm}_s{self.seed}_f{self.fold}'

    def u_ids_sha256(self) -> str:
        return _sha256_list(self.load_u_ids())

    # ------------------------------------------------------------------ validation
    def validate(self) -> dict:
        """Check every frozen invariant; raise ProtocolError on any violation."""
        lb = self.load_labels()
        ulb = self.load_ulb()
        man = self.load_manifest()
        split = self.load_split()
        u_ids, u_texts = self.load_unlabeled()

        label_ids = _ids(lb['id'])
        if len(label_ids) != self.budget or len(set(label_ids)) != self.budget:
            raise ProtocolError(f'label count/uniqueness: {len(label_ids)} / {len(set(label_ids))}')
        if set(man['fold_ids'][str(self.fold)]) != set(_ids(split['outer_holdout'])):
            raise ProtocolError('manifest fold_ids != split.outer_holdout')
        outer = set(_ids(split['outer_holdout']))
        groups = [set(_ids(g['hold_ids'])) for g in split['groups']]
        if outer | set().union(*groups) != set(label_ids):
            raise ProtocolError('outer holdout + teacher groups do not cover the label set')
        if set().union(*groups) != set(label_ids) - outer:
            raise ProtocolError('teacher groups do not partition the 200/400 training labels')
        for a in range(len(groups)):
            for b in range(a + 1, len(groups)):
                if groups[a] & groups[b]:
                    raise ProtocolError('teacher group holdouts overlap')

        u_set = set(u_ids)
        if u_set & set(label_ids):
            raise ProtocolError('unlabeled pool intersects labeled IDs')
        if u_set & outer:
            raise ProtocolError('unlabeled pool intersects outer holdout')
        ulb_ids = set(_ids(ulb['id']))
        if not u_set <= ulb_ids:
            raise ProtocolError('unlabeled pool not a subset of the unlabeled parquet')
        if len(u_texts) != len(u_ids):
            raise ProtocolError('text/ID length mismatch')

        tr, ho = self.student_unit()
        tej, teh, _ = self.teacher_unit(0)
        return {
            'budget': self.budget, 'seed': self.seed, 'fold': self.fold,
            'protocol_phase': self.phase,
            'n_labels': len(label_ids), 'n_outer': len(outer),
            'n_student_train': len(tr), 'n_student_holdout': len(ho),
            'n_teacher_train': len(tej), 'n_teacher_holdout': len(teh),
            'n_unlabeled': len(u_ids), 'n_unlabeled_source': len(ulb_ids),
            'u_ids_sha256': self.u_ids_sha256(),
            'label_ids_sha256': _sha256_list(label_ids),
            'outer_ids_sha256': _sha256_list(sorted(outer)),
            'split_sha256': _sha256_file(self.split_path),
            'manifest_sha256': _sha256_file(self.manifest_path),
            'pce_steps_bs16': self.pce_steps(),
        }


def assert_v2_output(protocol: str, path) -> None:
    """Real-path check: v2 outputs must live under <SSR_ASSETS>/m1_v2_final."""
    if protocol != 'v2':
        return
    base = (Path(os.environ.get('SSR_ASSETS', '/root/autodl-tmp/rankup_project')) / 'm1_v2_final').resolve()
    p = Path(path).resolve()
    if not (p == base or base in p.parents):
        raise SystemExit(f'v2 training must write under {base}, got {p}')
