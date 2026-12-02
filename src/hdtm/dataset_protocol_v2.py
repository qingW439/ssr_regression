#!/usr/bin/env python3
"""Unified entry point for EmoBank protocol v2 (frozen 6000-text pool, nested budgets)."""
from __future__ import annotations

import hashlib
import json
import os
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

A = Path('/root/autodl-tmp/rankup_project')
V2 = A / 'data/emobank_protocol_v2'
NAMESPACE = A / 'm1_v2_final'


def _sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for c in iter(lambda: f.read(1 << 20), b''):
            h.update(c)
    return h.hexdigest()


def _sha_ids(ids) -> str:
    h = hashlib.sha256()
    for i in ids:
        h.update(str(i).encode() + b'\n')
    return h.hexdigest()


def normalize_text(s) -> str:
    s = unicodedata.normalize('NFKC', str(s)).replace('\u200b', '').replace('\ufeff', '')
    return ' '.join(s.split()).casefold()


class ProtocolV2Error(RuntimeError):
    pass


class ProtocolV2:
    def __init__(self, budget: int, seed: int, fold: int, root: Path | None = None,
                 verify: bool = True):
        if budget not in (250, 500, 1000):
            raise ValueError(budget)
        if seed not in (0, 1, 2) or fold not in range(5):
            raise ValueError((seed, fold))
        self.budget, self.seed, self.fold = int(budget), int(seed), int(fold)
        self.root = Path(root or V2)
        self.project = self.root.parents[1]
        self.namespace = Path(os.environ.get('SSR_V2_NAMESPACE', str(self.project / 'm1_v2_final')))
        self.manifest = json.loads((self.root / 'DATASET_MANIFEST.json').read_text())
        self.hashes = json.loads((self.root / 'HASHES.json').read_text())
        self.label_path = self.root / 'labeled' / f'lb{budget}_s{seed}.parquet'
        self.ulb_path = self.root / 'unlabeled_pool.parquet'
        self.u_ids_path = self.root / 'unlabeled_ids.npy'
        self.fold_manifest_path = self.root / 'folds' / f'b{budget}_s{seed}' / 'fold_manifest.json'
        self.split_path = self.root / 'folds' / f'b{budget}_s{seed}' / f'B_s{seed}_f{fold}' / 'split.json'
        if verify:
            self.verify_hashes()

    # ---------------------------------------------------------------- hashes
    def rel_sha(self, rel: str) -> str:
        return self.hashes[rel]['sha256']

    def verify_hashes(self):
        for rel in ('unlabeled_pool.parquet', 'unlabeled_ids.npy',
                    str(self.label_path.relative_to(self.root)),
                    str(self.fold_manifest_path.relative_to(self.root)),
                    str(self.split_path.relative_to(self.root))):
            p = self.root / rel
            if not p.is_file():
                raise ProtocolV2Error(f'missing {p}')
            if _sha_file(p) != self.rel_sha(rel):
                raise ProtocolV2Error(f'hash mismatch for {p}')
        if _sha_ids(self.load_u_ids()) != self.manifest['unlabeled_ids_sha256']:
            raise ProtocolV2Error('unlabeled ID hash mismatch')

    # ---------------------------------------------------------------- loaders
    def load_manifest(self) -> dict:
        return json.loads(self.fold_manifest_path.read_text())

    def load_split(self) -> dict:
        d = json.loads(self.split_path.read_text())
        if d.get('phase') != 'v2' or int(d.get('budget')) != self.budget or int(d.get('seed')) != self.seed or int(d.get('fold')) != self.fold:
            raise ProtocolV2Error('split metadata mismatch')
        return d

    def load_labels(self) -> pd.DataFrame:
        from semilearn.datasets.nlp_datasets.emobank import read_gold
        return read_gold(self.label_path, expected_n=self.budget)

    def load_u_ids(self) -> list[str]:
        return [str(x) for x in np.load(self.u_ids_path, allow_pickle=True)]

    def load_unlabeled(self):
        from semilearn.datasets.nlp_datasets.emobank import read_unlabeled
        ids = self.load_u_ids()
        ulb = read_unlabeled(self.ulb_path, labeled_ids=set(self.load_labels()['id']))
        if list(ulb['id']) != ids:
            raise ProtocolV2Error('unlabeled order differs from frozen IDs')
        return ids, ulb['text'].tolist()

    def student_unit(self):
        lb = self.load_labels()
        hold = set(self.load_manifest()['fold_ids'][str(self.fold)])
        return lb[~lb['id'].isin(hold)].reset_index(drop=True), lb[lb['id'].isin(hold)].reset_index(drop=True)

    def teacher_unit(self, j: int):
        lb = self.load_labels()
        sp = self.load_split()
        outer = set(sp['outer_holdout'])
        g = set(sp['groups'][j]['hold_ids'])
        hold = outer | set(sp.get('query_ids', [])) | g
        tr = lb[~lb['id'].isin(hold)].reset_index(drop=True)
        ho = lb[lb['id'].isin(g)].reset_index(drop=True)
        return tr, ho, lb.iloc[0:0]

    def pce_steps(self, bs=16):
        return (len(self.load_u_ids()) + bs - 1) // bs

    # ---------------------------------------------------------------- output paths
    def unit_dir(self, init: str = 'raw', target: str = 'gauss') -> Path:
        return self.namespace / f'lb{self.budget}' / f'init-{init}' / f'target-{target}'

    def teacher_dir(self, init: str = 'raw', target: str = 'gauss') -> Path:
        return self.unit_dir(init, target) / 'teachers'

    def fused_dir(self, init: str = 'raw', target: str = 'gauss') -> Path:
        return self.unit_dir(init, target) / 'fused'

    def pretrain_dir(self, init: str = 'raw', target: str = 'gauss') -> Path:
        return self.unit_dir(init, target) / 'pretrain'

    def student_root(self, init: str = 'raw', target: str = 'gauss') -> Path:
        return self.unit_dir(init, target) / 'students'

    def teacher_path(self, j: int, init: str = 'raw', target: str = 'gauss') -> Path:
        return self.teacher_dir(init, target) / f'B_s{self.seed}_f{self.fold}_j{j}.npz'

    def fused_path(self, init: str = 'raw', target: str = 'gauss') -> Path:
        return self.fused_dir(init, target) / f'B_s{self.seed}_f{self.fold}.npz'

    def pretrain_path(self, tag: str = 'pce', init: str = 'raw', target: str = 'gauss') -> Path:
        return self.pretrain_dir(init, target) / f'{tag}_s{self.seed}_f{self.fold}.pth'

    def student_dir(self, arm: str, init: str = 'raw', target: str = 'gauss') -> Path:
        return self.student_root(init, target) / f'{arm}_s{self.seed}_f{self.fold}'

    def hu_target_path(self, init: str = 'raw', target: str = 'gauss') -> Path:
        return self.unit_dir(init, target) / 'targets' / f'hu_targets_s{self.seed}_f{self.fold}.npz'

    def dataset_sha256(self) -> str:
        return _sha_file(self.root / 'DATASET_MANIFEST.json')

    # ---------------------------------------------------------------- validation
    def validate(self) -> dict:
        lb = self.load_labels()
        ids, texts = self.load_unlabeled()
        man = self.load_manifest()
        sp = self.load_split()
        out = {'budget': self.budget, 'seed': self.seed, 'fold': self.fold,
               'n_labels': len(lb), 'n_unlabeled': len(ids),
               'n_student_train': len(self.student_unit()[0]),
               'n_student_hold': len(self.student_unit()[1]),
               'n_teacher_train': len(self.teacher_unit(0)[0]),
               'n_teacher_hold': len(self.teacher_unit(0)[1]),
               'pce_steps': self.pce_steps(),
               'u_ids_sha256': _sha_ids(ids), 'label_ids_sha256': _sha_ids(lb['id'].tolist())}
        # label sanity
        if lb[['V', 'A', 'D']].isna().any().any():
            raise ProtocolV2Error('missing labels')
        if not lb[['V', 'A', 'D']].apply(lambda c: c.between(1, 5).all()).all():
            raise ProtocolV2Error('labels outside [1,5]')
        if not np.allclose(lb[['V_norm', 'A_norm', 'D_norm']].to_numpy(),
                           (lb[['V', 'A', 'D']].to_numpy() - 1) / 4, atol=2e-7):
            raise ProtocolV2Error('normalization mismatch')
        # split sanity
        outer = set(sp['outer_holdout'])
        if outer != set(man['fold_ids'][str(self.fold)]):
            raise ProtocolV2Error('manifest/split holdout mismatch')
        groups = [set(g['hold_ids']) for g in sp['groups']]
        if len(groups) != 4 or set().union(*groups) != set(lb['id']) - outer:
            raise ProtocolV2Error('teacher groups do not partition outer train')
        for a in range(4):
            for b in range(a + 1, 4):
                if groups[a] & groups[b]:
                    raise ProtocolV2Error('teacher groups overlap')
        # ID / text isolation between labels and unlabeled pool
        if set(ids) & set(lb['id']):
            raise ProtocolV2Error('labeled/unlabeled ID overlap')
        ulb = pd.read_parquet(self.ulb_path)
        lab = lb[['id', 'text']]
        lh = set(lab['text'].map(normalize_text))
        uh = set(ulb['text'].map(normalize_text))
        if lh & uh:
            raise ProtocolV2Error(f'labeled/unlabeled text overlap: {len(lh & uh)}')
        # DEV text isolation (id/text only; dev labels never read)
        dev = pd.read_parquet(A / 'data/emobank_processed/dev_gold.parquet', columns=['id', 'text'])
        dh = set(dev['text'].map(normalize_text))
        if (lh | uh) & dh:
            raise ProtocolV2Error('train pool overlaps DEV text')
        out['ok'] = True
        return out
