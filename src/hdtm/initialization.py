#!/usr/bin/env python3
"""Single resolver for encoder initialization weights (raw / uvr_v2 / uvr_legacy)."""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path

A = Path(os.environ.get('SSR_ASSETS', '/root/autodl-tmp/rankup_project'))
KINDS = ('raw', 'uvr_v2', 'uvr_legacy')


def sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for c in iter(lambda: f.read(1 << 20), b''):
            h.update(c)
    return h.hexdigest()


@dataclass(frozen=True)
class InitSpec:
    kind: str
    path: Path
    weight_sha256: str


_CACHE = {}

def resolve_init(kind: str, protocol: str = 'v2', root: Path | None = None) -> InitSpec:
    root = Path(root or A)
    key = (kind, protocol, str(root))
    if key in _CACHE:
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
        path = root / 'pretrained/roberta-base-uvr-v2'
        man = path / 'INIT_MANIFEST.json'
        w = path / 'model.safetensors'
        if not man.is_file() or not w.is_file():
            raise SystemExit('uvr_v2 initialization is absent; train it on the frozen 6000-text pool first')
        m = json.loads(man.read_text())
        got = sha_file(w)
        if m.get('weight_sha256') != got or m.get('protocol') != 'v2' or int(m.get('corpus_n', -1)) != 6000:
            raise SystemExit('uvr_v2 manifest/hash/protocol mismatch; refusing to load')
        spec = InitSpec('uvr_v2', path, got); _CACHE[key] = spec; return spec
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
