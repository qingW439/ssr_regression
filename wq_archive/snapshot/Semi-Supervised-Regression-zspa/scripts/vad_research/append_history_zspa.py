#!/usr/bin/env python3
"""Append exactly one JSON object (from a file) to the shared run_history.jsonl."""
import json
import sys
from pathlib import Path

HIST = Path('/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-comp2/outputs/auto_search/run_history.jsonl')


def main():
    if len(sys.argv) != 2:
        raise SystemExit('usage: append_history_zspa.py entry.json')
    entry = json.loads(Path(sys.argv[1]).read_text())
    for k in ('run_id', 'task_id', 'status', 'exit_code', 'ts', 'artifacts'):
        if k not in entry:
            raise SystemExit(f'missing required field {k}')
    before = HIST.read_text().count('\n')
    with open(HIST, 'a', encoding='utf-8') as f:
        f.write(json.dumps(entry, ensure_ascii=False) + '\n')
    after = HIST.read_text().count('\n')
    # verify the line is present and parses
    last = HIST.read_text().splitlines()[-1]
    parsed = json.loads(last)
    if parsed.get('run_id') != entry['run_id']:
        raise SystemExit('appended line does not match run_id')
    print(json.dumps({'appended': True, 'run_id': entry['run_id'],
                      'line_count_before': before, 'line_count_after': after,
                      'verified': True}))


if __name__ == '__main__':
    main()
