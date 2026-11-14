#!/usr/bin/env python3
"""Append JSON-line entries to run_history.jsonl under an advisory file lock."""
import fcntl
import json
import sys
from pathlib import Path

path = Path(sys.argv[1])
entries = json.loads(Path(sys.argv[2]).read_text(encoding='utf-8'))
if isinstance(entries, dict):
    entries = [entries]
path.parent.mkdir(parents=True, exist_ok=True)
with open(path, 'a+', encoding='utf-8') as f:
    fcntl.flock(f.fileno(), fcntl.LOCK_EX)
    f.seek(0)
    existing = f.read()
    ids = set()
    for line in existing.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            ids.add(json.loads(line).get('run_id'))
        except Exception:
            pass
    before = len([x for x in existing.splitlines() if x.strip()])
    added = []
    for e in entries:
        if e.get('run_id') in ids:
            print(f'SKIP duplicate {e.get("run_id")}')
            continue
        f.seek(0, 2)
        f.write(json.dumps(e, ensure_ascii=False, separators=(',', ':')) + '\n')
        added.append(e.get('run_id'))
        ids.add(e.get('run_id'))
    f.flush()
    f.seek(0)
    after = len([x for x in f.read().splitlines() if x.strip()])
    fcntl.flock(f.fileno(), fcntl.LOCK_UN)
print(json.dumps({'path': str(path), 'before': before, 'after': after,
                  'added': added}, indent=2))
