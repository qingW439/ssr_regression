#!/usr/bin/env python3
"""Physical move of historical dirs into 05_History (same-fs rename, no copy)."""
import csv
import shutil
import subprocess
from pathlib import Path

ROOT = Path('/root/autodl-tmp/rankup_project')
HIST = ROOT / '05_History'
OW = HIST / 'old_worktrees'
OW.mkdir(parents=True, exist_ok=True)

# 1. Remove previous logical-view symlinks that would conflict with the physical move.
removed_links = 0
for p in [OW, HIST / 'old_protocol', HIST / 'unresolved']:
    if not p.exists():
        continue
    for child in p.iterdir():
        if child.is_symlink():
            # keep symlinks that point INSIDE kept dirs (m1_clean_final/matched); remove those pointing to top-level entries being moved
            tgt = str(child.resolve())
            if '/rankup_project/' in tgt and not any(k in tgt for k in ('/m1_clean_final/', '/matched/', '/data/', '/pretrained/', '/envs/')):
                child.unlink()
                removed_links += 1
print('removed_links', removed_links)

KEEP = {
    '01_EmoBank', '02_MixedEmotions', '03_Tourism', '04_Shared', '05_History', '06_Management',
    'data', 'pretrained', 'envs', 'third_party', 'matched', 'm1_clean_final',
    'ssr_regression', 'ssr_clean', 'ssr_compare', 'ssr_compare_round12',
    'ssr_formal', 'ssr_supervisor_gate', 'ssr_v2_interface_audit',
    'M1_BASELINE_V2_3SEED.csv', 'Semi-Supervised-Regression', 'Semi-Supervised-Regression-vadswap',
}

rows = []
moved = 0
for entry in sorted(ROOT.iterdir()):
    name = entry.name
    if name in KEEP or name.startswith('0'):
        continue
    if name.startswith('Semi-Supervised-Regression') or name.startswith('SSR-'):
        target = OW
    elif name == 'legacy_runs':
        target = HIST / 'old_protocol'
    elif name.startswith('m1_'):
        target = OW
    else:
        continue
    dst = target / name
    if dst.exists() or dst.is_symlink():
        rows.append({'src': str(entry), 'dst': str(dst), 'action': 'SKIP_CONFLICT', 'moved': 0})
        continue
    target.mkdir(parents=True, exist_ok=True)
    try:
        shutil.move(str(entry), str(target))
        rows.append({'src': str(entry), 'dst': str(dst), 'action': 'MOVED', 'moved': 1})
        moved += 1
    except Exception as e:
        rows.append({'src': str(entry), 'dst': str(dst), 'action': f'ERR:{str(e)[:70]}', 'moved': 0})

out = ROOT / '06_Management' / 'inventory'
out.mkdir(parents=True, exist_ok=True)
with open(out / 'PHYSICAL_RELOCATION_PLAN.csv', 'w', newline='', encoding='utf-8-sig') as f:
    w = csv.DictWriter(f, fieldnames=['src', 'dst', 'action', 'moved'])
    w.writeheader(); w.writerows(rows)
print('moved', moved, 'rows', len(rows))
print('top_dirs', subprocess.run(['bash', '-c', 'find . -mindepth 1 -maxdepth 1 -type d | wc -l'], cwd=ROOT, capture_output=True, text=True).stdout.strip())
print('top_links', subprocess.run(['bash', '-c', 'find . -mindepth 1 -maxdepth 1 -type l | wc -l'], cwd=ROOT, capture_output=True, text=True).stdout.strip())
