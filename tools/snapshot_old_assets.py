#!/usr/bin/env python3
"""Snapshot legacy data assets so later audits can prove they were not overwritten."""
import hashlib
import json
from pathlib import Path

A = Path('/root/autodl-tmp/rankup_project')
OUT = A / 'data/emobank_protocol_v2/audit/OLD_ASSETS_HASHES.json'
OLD = A / 'data/emobank_processed'


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for c in iter(lambda: f.read(1 << 20), b''):
            h.update(c)
    return h.hexdigest()


files = {}
for p in sorted(OLD.rglob('*')):
    if p.is_file():
        files[str(p.relative_to(A))] = {'sha256': sha(p), 'bytes': p.stat().st_size}
OUT.write_text(json.dumps(files, indent=2) + '\n')
print(len(files), OUT)
