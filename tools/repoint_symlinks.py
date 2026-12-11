#!/usr/bin/env python3
"""Re-point 540 experiment symlinks to new physical paths + patch code roots."""
from pathlib import Path

ROOT = Path('/root/autodl-tmp/rankup_project')
EB = ROOT / '01_EmoBank'
CLEAN = EB / 'm1_clean_final'
MATCHED = EB / 'matched'

MAIN = ['supervised_mlp', 'aan', 'mean_teacher', 'rankup_rda_uvr', 'hpl_uvr', 'ssr_rcus_uvr', 'hs', 'hdtm']
ABL = ['hu', 'ths', 'hdtd']
EXT = ['pce']

def unit_src(model, b, s, f):
    if model in ('supervised_mlp', 'mean_teacher', 'rankup_rda_uvr', 'ssr_rcus_uvr'):
        key = 'rcus_uvr' if model == 'ssr_rcus_uvr' else model
        return MATCHED / 'formal' / f'lb{b}' / key / f'{key}_b{b}_s{s}_f{f}'
    if model == 'aan':
        return CLEAN / 'external' / 'formal' / 'aan' / f'aan_b{b}_s{s}_f{f}'
    if model == 'hpl_uvr':
        return CLEAN / 'formal' / f'lb{b}' / 'init-uvr_clean' / 'target-gauss' / 'students' / f'hpl_s{s}_f{f}'
    return CLEAN / 'formal' / f'lb{b}' / 'init-uvr_clean' / 'target-gauss' / 'students' / f'{model}_s{s}_f{f}'

fixed = 0
for group, models in (('main', MAIN), ('ablation', ABL), ('extension', EXT)):
    for m in models:
        for b in (250, 500, 1000):
            for s in (0, 1, 2):
                for f in range(5):
                    dst = EB / 'experiments' / group / m / f'lb{b}' / f'seed{s}' / f'fold{f}'
                    src = unit_src(m, b, s, f)
                    if dst.is_symlink() or dst.exists():
                        dst.unlink()
                    if src.exists():
                        dst.parent.mkdir(parents=True, exist_ok=True)
                        dst.symlink_to(src, target_is_directory=True)
                        fixed += 1
print('re-linked', fixed)

# Patch compare_results.py root constants
cr = EB / 'code' / 'ssr_compare' / 'tools' / 'compare_results.py'
s = cr.read_text()
s = s.replace("A = Path('/root/autodl-tmp/rankup_project')", "A = Path('/root/autodl-tmp/rankup_project/01_EmoBank')")
s = s.replace("REPO = A / 'ssr_compare'", "REPO = A / 'code' / 'ssr_compare'")
cr.write_text(s)
print('patched compare_results.py')

# Patch budget_protocol.py default root
bp = EB / 'code' / 'ssr_compare' / 'src' / 'hdtm' / 'budget_protocol.py'
t = bp.read_text()
t = t.replace("'/root/autodl-tmp/rankup_project'", "'/root/autodl-tmp/rankup_project/01_EmoBank'")
bp.write_text(t)
print('patched budget_protocol.py')
