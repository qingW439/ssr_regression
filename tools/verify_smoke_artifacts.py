#!/usr/bin/env python3
"""Hash verified TEST-ONLY smoke artifacts, then optionally free their disk.

Smoke outputs are not formal results.  When disk capacity is tight they may be
removed *after* every file has been hashed into SMOKE_VERIFIED.json and the
small result/log files have been copied to m1_v2_final/smoke_logs/.
"""
import argparse
import hashlib
import json
import shutil
import time
from pathlib import Path

A = Path('/root/autodl-tmp/rankup_project')
SMOKE = A / 'm1_v2_final/_smoke_all'
OLD = A / 'm1_v2_final/_smoke'
OUT = A / 'm1_v2_final/SMOKE_VERIFIED.json'
RESULT = A / 'm1_v2_final/SMOKE_RESULTS_FINAL.json'
LOGS = A / 'm1_v2_final/smoke_logs'


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for c in iter(lambda: f.read(8 << 20), b''):
            h.update(c)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--delete-after', action='store_true')
    a = ap.parse_args()
    res_p = SMOKE / 'SMOKE_RESULTS.json'
    if not res_p.is_file():
        raise SystemExit('missing SMOKE_RESULTS.json')
    res = json.loads(res_p.read_text())
    expected = [f'lb{b}_{init}' for b in (250, 500, 1000) for init in ('raw', 'uvr_v2')]
    if res.get('status') != 'PASS' or sorted(res.get('combos', [])) != sorted(expected):
        raise SystemExit(f'smoke not PASS/complete: {res}')
    files = []
    total = 0
    roots = [SMOKE / f'lb{b}' for b in (250, 500, 1000)] + [SMOKE / f'lb{b}_{init}.log'
                                                            for b in (250, 500, 1000)
                                                            for init in ('raw', 'uvr_v2')]
    for root in roots:
        if root.is_file():
            items = [root]
        elif root.is_dir():
            items = [p for p in root.rglob('*') if p.is_file()]
        else:
            raise SystemExit(f'missing smoke root {root}')
        for p in sorted(items):
            size = p.stat().st_size
            total += size
            files.append({'path': str(p.relative_to(A)), 'bytes': size, 'sha256': sha(p)})
    LOGS.mkdir(parents=True, exist_ok=True)
    for p in SMOKE.glob('*.log'):
        shutil.copy2(p, LOGS / p.name)
    shutil.copy2(res_p, RESULT)
    stamp = {'status': 'PASS', 'PASS': True, 'combos': res['combos'],
             'test_only': True, 'git_head': __import__('subprocess').check_output(
                 ['git', '-C', str(A / 'ssr_regression'), 'rev-parse', 'HEAD'], text=True).strip(),
             'created': time.strftime('%F %T'), 'n_files': len(files), 'bytes': total,
             'files': files, 'result_copy': str(RESULT), 'logs_copy': str(LOGS)}
    OUT.write_text(json.dumps(stamp, indent=2) + '\n')
    print(json.dumps({'PASS': True, 'files': len(files), 'bytes': total,
                      'stamp': str(OUT)}, indent=2))
    if a.delete_after:
        # Only TEST-ONLY trees under m1_v2_final are removed.
        for p in (OLD, SMOKE):
            if p.exists():
                if A / 'm1_v2_final' not in p.parents:
                    raise SystemExit(f'refusing to delete outside m1_v2_final: {p}')
                shutil.rmtree(p)
        print(json.dumps({'deleted': [str(OLD), str(SMOKE)],
                          'kept': [str(OUT), str(RESULT), str(LOGS)]}, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
