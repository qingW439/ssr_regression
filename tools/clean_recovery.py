"""Quarantine incomplete clean stage outputs without deleting them."""
import hashlib
import json
import shutil
import time
from pathlib import Path

A = Path('/root/autodl-tmp/rankup_project')
QUARANTINE = A / 'm1_clean_final/quarantine'


def _sha(p):
    if not p.is_file():
        return None
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for c in iter(lambda: f.read(1 << 20), b''):
            h.update(c)
    return h.hexdigest()


def _manifest(path):
    if path.is_file():
        return [{'path': str(path), 'bytes': path.stat().st_size, 'sha256': _sha(path)}]
    out = []
    if path.is_dir():
        for p in sorted(path.rglob('*')):
            if p.is_file():
                out.append({'path': str(p), 'bytes': p.stat().st_size, 'sha256': _sha(p)})
    return out


def quarantine(path, unit, stage, reason):
    path = Path(path)
    if not path.exists():
        return None
    if path.is_dir() and not any(path.iterdir()):
        path.rmdir()
        return None
    QUARANTINE.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime('%Y%m%dT%H%M%S')
    dest = QUARANTINE / f'{stamp}_{unit}_{stage}'
    n = 1
    while dest.exists():
        dest = QUARANTINE / f'{stamp}_{unit}_{stage}_{n}'
        n += 1
    meta = {'unit': unit, 'stage': stage, 'reason': reason,
            'original_path': str(path), 'quarantined_at': time.strftime('%F %T'),
            'files': _manifest(path)}
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(path), str(dest))
    mp = (dest / '_quarantine.json') if dest.is_dir() else dest.with_name(dest.name + '.quarantine.json')
    mp.write_text(json.dumps(meta, indent=2) + '\n')
    return dest


def ensure_clean(path, unit, stage, is_valid):
    path = Path(path)
    if is_valid():
        return True, None
    return False, quarantine(path, unit, stage, 'invalid or incomplete stage output')
