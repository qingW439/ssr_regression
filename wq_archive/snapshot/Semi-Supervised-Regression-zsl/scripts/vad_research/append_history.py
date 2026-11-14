#!/usr/bin/env python3
"""Append validated JSONL entries to the shared auto_search run_history."""
import json
import sys
from pathlib import Path

hist = Path(sys.argv[1])
entries = json.loads(Path(sys.argv[2]).read_text(encoding='utf-8'))
required = ('run_id', 'ts', 'status', 'exit_code', 'metrics', 'artifacts')
before = sum(1 for _ in hist.open(encoding='utf-8')) if hist.exists() else 0
with hist.open('a', encoding='utf-8') as f:
    for e in entries:
        missing = [k for k in required if k not in e]
        if missing:
            raise SystemExit(f'missing fields {missing} in {e.get("run_id")}')
        f.write(json.dumps(e, ensure_ascii=False) + '\n')
after = sum(1 for _ in hist.open(encoding='utf-8'))
print(f'APPENDED {len(entries)} entries: {before} -> {after}')
