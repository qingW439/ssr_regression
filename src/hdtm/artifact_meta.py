#!/usr/bin/env python3
"""Artifact provenance metadata for protocol v2 caches and runs."""
from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

from dataset_protocol_v2 import normalize_text


def sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for c in iter(lambda: f.read(1 << 20), b''):
            h.update(c)
    return h.hexdigest()


def sha_ids(ids) -> str:
    h = hashlib.sha256()
    for i in ids:
        h.update(str(i).encode() + b'\n')
    return h.hexdigest()


def sha_texts(texts) -> str:
    h = hashlib.sha256()
    for t in texts:
        h.update(normalize_text(t).encode('utf-8') + b'\n')
    return h.hexdigest()


def config_sha(cfg: dict) -> str:
    clean = {k: (str(v) if isinstance(v, Path) else v) for k, v in cfg.items()}
    return hashlib.sha256(json.dumps(clean, sort_keys=True, default=str).encode()).hexdigest()


def git_commit(repo: Path | None = None) -> str:
    try:
        return subprocess.check_output(['git', '-C', str(repo or Path(__file__).resolve().parents[2]),
                                        'rev-parse', 'HEAD'], text=True).strip()
    except Exception:
        return 'unknown'


def build_meta(P, **extra) -> dict:
    lb = P.load_labels()
    uids, utexts = P.load_unlabeled()
    meta = {
        'protocol_version': P.protocol,
        'dataset_sha256': P.v2.dataset_sha256() if getattr(P, 'protocol', None) == 'v2' else '',
        'budget': P.budget, 'seed': P.seed, 'fold': P.fold,
        'init_kind': getattr(P, 'init_kind', 'raw'), 'target': getattr(P, 'target', 'gauss'),
        'label_ids_sha256': sha_ids(lb['id'].tolist()),
        'uids_sha256': sha_ids(uids), 'utexts_sha256': sha_texts(utexts),
        'git_commit': git_commit(),
    }
    meta.update(extra)
    return meta


def meta_json(meta: dict) -> str:
    return json.dumps(meta, sort_keys=True, default=str)


def parse_meta(value, name: str = 'artifact') -> dict:
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError as exc:
            raise SystemExit(f'{name}: invalid metadata JSON: {exc}') from exc
    if not isinstance(value, dict):
        raise SystemExit(f'{name}: metadata must be a JSON object or dictionary')
    return value


def validate_meta(meta: dict | str, P, require: dict | None = None, name: str = 'artifact') -> None:
    meta = parse_meta(meta, name)
    if not isinstance(meta, dict) or meta.get('protocol_version') != 'v2':
        raise SystemExit(f'{name}: missing/invalid protocol metadata')
    checks = {
        'dataset_sha256': P.v2.dataset_sha256(),
        'budget': P.budget, 'seed': P.seed, 'fold': P.fold,
        'label_ids_sha256': sha_ids(P.load_labels()['id'].tolist()),
        'uids_sha256': sha_ids(P.load_u_ids()),
        'utexts_sha256': sha_texts(P.load_unlabeled()[1]),
    }
    checks.update(require or {})
    for k, v in checks.items():
        if meta.get(k) != v:
            raise SystemExit(f'{name}: metadata {k}={meta.get(k)!r} != expected {v!r}')
