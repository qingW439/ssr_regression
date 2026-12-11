#!/usr/bin/env python3
"""Fix code roots + re-point broken teacher symlinks after physical move."""
from pathlib import Path

EB = Path('/root/autodl-tmp/rankup_project/01_EmoBank')
CODE = EB / 'code' / 'ssr_compare'
SRC = CODE / 'src'

# 1. Fix A and REPO in the formal matched trainers + backbone
fix_files = [
    SRC / 'matched' / 'backbone.py',
    SRC / 'matched' / 'train_mean_teacher.py',
    SRC / 'matched' / 'train_rankuprda_uvr.py',
    SRC / 'matched' / 'train_rcus_uvr.py',
    SRC / 'matched' / 'train_srv_slstm.py',
    SRC / 'matched' / 'train_gaussianmatch.py',
]
for f in fix_files:
    if not f.exists():
        continue
    s = f.read_text()
    s = s.replace("A = Path('/root/autodl-tmp/rankup_project')",
                  "A = Path('/root/autodl-tmp/rankup_project/01_EmoBank')")
    s = s.replace("REPO = A / 'ssr_clean'", "REPO = A / 'code' / 'ssr_compare'")
    s = s.replace("REPO = A / 'ssr_compare'", "REPO = A / 'code' / 'ssr_compare'")
    f.write_text(s)
    print('patched', f.relative_to(CODE))

# 2. Re-point broken symlinks under 01_EmoBank
REMAP = [
    ('/root/autodl-tmp/rankup_project/m1_clean_final', '/root/autodl-tmp/rankup_project/01_EmoBank/m1_clean_final'),
    ('/root/autodl-tmp/rankup_project/matched', '/root/autodl-tmp/rankup_project/01_EmoBank/matched'),
    ('/root/autodl-tmp/rankup_project/data', '/root/autodl-tmp/rankup_project/01_EmoBank/data'),
    ('/root/autodl-tmp/rankup_project/pretrained', '/root/autodl-tmp/rankup_project/01_EmoBank/pretrained'),
]
fixed, removed = 0, 0
for l in list(EB.rglob('*')):
    if not l.is_symlink():
        continue
    if l.exists():
        continue  # already valid
    old = str(l.resolve(strict=False))
    new = old
    for a, b in REMAP:
        if old.startswith(a):
            new = b + old[len(a):]
            break
    l.unlink()
    if new != old and Path(new).exists():
        l.symlink_to(new)
        fixed += 1
    else:
        removed += 1
print(f'repointed={fixed} removed_broken={removed}')

# verify no broken left
broken = [p for p in EB.rglob('*') if p.is_symlink() and not p.exists()]
print('remaining_broken=', len(broken))
for b in broken[:5]:
    print('  still-broken:', b)
