#!/usr/bin/env python3
"""Single resolver for encoder initialization weights (raw / uvr_v2 / uvr_legacy)."""
from __future__ import annotations

import hashlib
import json
import os
import numpy as np
import pandas as pd
from dataclasses import dataclass
from pathlib import Path

A = Path(os.environ.get('SSR_ASSETS', '/root/autodl-tmp/rankup_project'))
KINDS = ('raw', 'uvr_v2', 'uvr_legacy')


def sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        offset = 0
        while True:
            c = f.read(8 << 20)
            if not c:
                break
            h.update(c)
            if hasattr(os, 'posix_fadvise'):
                try:
                    os.posix_fadvise(f.fileno(), offset, len(c), os.POSIX_FADV_DONTNEED)
                except OSError:
                    pass
            offset += len(c)
    return h.hexdigest()


@dataclass(frozen=True)
class InitSpec:
    kind: str
    path: Path
    weight_sha256: str


_CACHE = {}


def sha_ids(ids) -> str:
    h = hashlib.sha256()
    for value in ids:
        h.update(str(value).encode('utf-8') + b'\n')
    return h.hexdigest()


def sha_texts(texts) -> str:
    from dataset_protocol_v2 import normalize_text
    h = hashlib.sha256()
    for value in texts:
        h.update(normalize_text(value).encode('utf-8') + b'\n')
    return h.hexdigest()


def frozen_pool(root: Path):
    v2 = root / 'data/emobank_protocol_v2'
    from dataset_protocol_v2 import ProtocolV2
    ProtocolV2(500, 0, 0, root=v2, verify=True)
    ids = [str(x) for x in np.load(v2 / 'unlabeled_ids.npy', allow_pickle=True)]
    frame = pd.read_parquet(v2 / 'unlabeled_pool.parquet')
    texts = frame['text'].tolist()
    if (list(frame.columns) != ['id', 'text'] or len(ids) != 6000
            or list(frame['id'].astype(str)) != ids or len(texts) != 6000):
        raise SystemExit('frozen v2 unlabeled pool/ID order mismatch')
    return ids, texts


def validate_uvr_v2(root: Path) -> InitSpec:
    path = root / 'pretrained/roberta-base-uvr-v2'
    man, w = path / 'INIT_MANIFEST.json', path / 'model.safetensors'
    if not man.is_file() or not w.is_file():
        raise SystemExit('BLOCKED: uvr_v2 is not trained on the frozen 6000-text pool')
    m = json.loads(man.read_text())
    ids, texts = frozen_pool(root)
    checks = {'protocol': 'v2', 'corpus_n': 6000,
              'corpus_ids_sha256': sha_ids(ids), 'corpus_text_sha256': sha_texts(texts),
              'base_weight_sha256': sha_file(root / 'pretrained/roberta-base/model.safetensors'),
              'weight_sha256': sha_file(w), 'optimizer_updates': 94,
              'epochs': 1, 'batch_size': 64, 'lr': 3e-5, 'temperature': 0.05,
              'max_len': 128, 'weight_decay': 0.01, 'seed': 20261105,
              'no_labels': True, 'no_dev': True, 'no_test': True}
    for key, expected in checks.items():
        if m.get(key) != expected:
            raise SystemExit(f'uvr_v2 {key} provenance mismatch; refusing to load')
    if m.get('access_ids_sha256') != checks['corpus_ids_sha256'] or m.get('access_text_sha256') != checks['corpus_text_sha256']:
        raise SystemExit('uvr_v2 real corpus access trace mismatch')
    trace_path = path / 'ACCESS_TRACE.json'
    if not trace_path.is_file() or sha_file(trace_path) != m.get('access_trace_sha256'):
        raise SystemExit('uvr_v2 access trace missing or corrupt')
    trace = json.loads(trace_path.read_text())
    batches = trace.get('batch_ids', [])
    accessed = [str(x) for batch in batches for x in batch]
    if (trace.get('optimizer_updates') != 94 or len(batches) != 94
            or len(accessed) != 6000 or sorted(accessed) != sorted(ids)
            or len(set(accessed)) != 6000):
        raise SystemExit('uvr_v2 actual per-step ID access differs from frozen pool')
    return InitSpec('uvr_v2', path, checks['weight_sha256'])

def resolve_init(kind: str, protocol: str = 'v2', root: Path | None = None) -> InitSpec:
    root = Path(root or A)
    key = (kind, protocol, str(root))
    if key in _CACHE and kind != 'uvr_v2':
        return _CACHE[key]
    if kind not in KINDS:
        raise ValueError(f'init must be one of {KINDS}, got {kind}')
    if protocol == 'v2' and kind == 'uvr_legacy':
        raise SystemExit('v2 training must not use the legacy UVR checkpoint (evaluation-text overlap)')
    if kind == 'raw':
        path = root / 'pretrained/roberta-base'
        w = path / 'model.safetensors'
        if not w.is_file():
            raise SystemExit(f'missing raw initialization: {w}')
        spec = InitSpec('raw', path, sha_file(w)); _CACHE[key] = spec; return spec
    if kind == 'uvr_v2':
        return validate_uvr_v2(root)
    # legacy
    path = root / 'pretrained/roberta-base-simcse'
    w = path / 'model.safetensors'
    if not w.is_file():
        raise SystemExit(f'missing legacy UVR: {w}')
    spec = InitSpec('uvr_legacy', path, sha_file(w)); _CACHE[key] = spec; return spec


def assert_v2_output(protocol: str, path, root: Path | None = None) -> None:
    """Real-path check: v2 outputs must live under <root>/m1_v2_final."""
    if protocol != 'v2':
        return
    base = (Path(root or A) / 'm1_v2_final').resolve()
    p = Path(path).resolve()
    if not (p == base or base in p.parents):
        raise SystemExit(f'v2 training must write under {base}, got {p}')
