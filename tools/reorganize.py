#!/usr/bin/env python3
"""Logical reorganization of rankup_project into 01-06 (symlink-based, no copy).

Physical files stay where code expects them; the new tree references them.
No GPU, no training, no deletion of valid weights.
"""
import csv
import json
import os
from pathlib import Path

ROOT = Path('/root/autodl-tmp/rankup_project')
EB = ROOT / '01_EmoBank'
SH = ROOT / '04_Shared'
HI = ROOT / '05_History'
MG = ROOT / '06_Management'
MATCHED = ROOT / 'matched'
CLEAN = ROOT / 'm1_clean_final'

MAIN = ['supervised_mlp', 'aan', 'mean_teacher', 'rankup_rda_uvr', 'hpl_uvr', 'ssr_rcus_uvr', 'hs', 'hdtm']
ABL = ['hu', 'ths', 'hdtd']
EXT = ['pce']

# where each model's units actually live
def unit_src(model, b, s, f):
    if model in ('supervised_mlp', 'mean_teacher', 'rankup_rda_uvr', 'ssr_rcus_uvr'):
        key = {'ssr_rcus_uvr': 'rcus_uvr'}[model] if model == 'ssr_rcus_uvr' else model
        return MATCHED / 'formal' / f'lb{b}' / key / f'{key}_b{b}_s{s}_f{f}'
    if model == 'aan':
        return CLEAN / 'external' / 'formal' / 'aan' / f'aan_b{b}_s{s}_f{f}'
    if model == 'hpl_uvr':
        return CLEAN / 'formal' / f'lb{b}' / 'init-uvr_clean' / 'target-gauss' / 'students' / f'hpl_s{s}_f{f}'
    # internal (hs, hdtm, hu, ths, hdtd, pce)
    return CLEAN / 'formal' / f'lb{b}' / 'init-uvr_clean' / 'target-gauss' / 'students' / f'{model}_s{s}_f{f}'

def link(dst, src):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_symlink() or dst.exists():
        return False
    if src.exists():
        dst.symlink_to(src, target_is_directory=True)
        return True
    return False

def build():
    rows = []
    for group, models in (('main', MAIN), ('ablation', ABL), ('extension', EXT)):
        for m in models:
            for b in (250, 500, 1000):
                for s in (0, 1, 2):
                    for f in range(5):
                        src = unit_src(m, b, s, f)
                        dst = EB / 'experiments' / group / m / f'lb{b}' / f'seed{s}' / f'fold{f}'
                        ok = link(dst, src)
                        rows.append({'group': group, 'model': m, 'budget': b, 'seed': s, 'fold': f,
                                     'src': str(src), 'dst': str(dst), 'linked': 1 if ok else 0,
                                     'src_exists': 1 if src.exists() else 0})
    return rows

def main():
    if (MG/'inventory'/'REORGANIZATION_ACCEPTANCE.json').exists():
        raise RuntimeError('Archive finalized; do not overwrite manifests. Use reorg_finalize_4090.py.')
    dirs = [EB/'data', EB/'pretrained', EB/'teachers', EB/'results', EB/'manifests', EB/'logs',
            EB/'experiments'/'main', EB/'experiments'/'ablation', EB/'experiments'/'extension',
            ROOT/'02_MixedEmotions'/'data',
            SH/'pretrained', SH/'repositories', SH/'environments']
    dirs += [ROOT/'03_Tourism'/x for x in ['reviews', 'travel_notes', 'existing_experiments']]
    dirs += [HI/x for x in ['old_protocol', 'external_original', 'closed_methods', 'recovery', 'failed_runs', 'unresolved']]
    dirs += [MG/x for x in ['harness', 'inventory', 'git_records', 'task_state']]
    for d in dirs:
        d.mkdir(parents=True, exist_ok=True)
    # data / pretrained / shared
    link(EB/'data'/'emobank_source', ROOT/'data'/'emobank_source')
    link(EB/'data'/'emobank_processed', ROOT/'data'/'emobank_processed')
    link(EB/'data'/'emobank_protocol_v2', ROOT/'data'/'emobank_protocol_v2')
    link(EB/'data'/'emobank_protocol_v2_clean', ROOT/'data'/'emobank_protocol_v2_clean')
    link(EB/'pretrained'/'roberta-base-uvr-clean', ROOT/'pretrained'/'roberta-base-uvr-clean')
    link(SH/'pretrained'/'roberta-base', ROOT/'pretrained'/'roberta-base')
    link(SH/'pretrained'/'glove_840b_300d_subset.npz', ROOT/'pretrained'/'glove_840b_300d_subset.npz')
    link(SH/'repositories'/'third_party', ROOT/'third_party')
    link(SH/'environments'/'envs', ROOT/'envs')
    # teachers / results / logs
    link(EB/'results'/'prior_reports', MATCHED/'reports')
    link(EB/'logs'/'matched_250_1000', MATCHED/'logs_250_1000')
    # history
    link(HI/'old_protocol'/'legacy_runs', ROOT/'legacy_runs')
    link(HI/'external_original'/'formal', CLEAN/'external'/'formal')
    link(HI/'unresolved'/'m1_cache_gate', ROOT/'m1_cache_gate')
    # README
    (ROOT/'02_MixedEmotions'/'README.md').write_text(
        '# MixedEmotions (第二数据集)\n\n状态：DATASET2_NOT_STARTED（本轮不训练）。\n'
        '计划：250 标签、8 正式模型、3 seeds × 5 folds、120 评价单元、最多 60 教师单元、独立 UVR 一次。\n', encoding='utf-8')
    rows = build()
    # manifests
    out = MG/'inventory'
    with open(out/'FORMAL_EXPERIMENT_MANIFEST.csv', 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    with open(out/'RELOCATION_MANIFEST.csv', 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=['src','dst','linked','src_exists'])
        w.writeheader()
        for r in rows:
            w.writerow({k: r[k] for k in ('src','dst','linked','src_exists')})
    st = {}
    for r in rows:
        st[r['group']] = st.get(r['group'], {'units':0,'linked':0,'src_exists':0})
        st[r['group']]['units'] += 1
        st[r['group']]['linked'] += r['linked']
        st[r['group']]['src_exists'] += r['src_exists']
    (out/'FORMAL_UNIT_COUNTS.json').write_text(json.dumps(st, indent=2), encoding='utf-8')
    print(json.dumps(st, indent=2))
    print('rows', len(rows))

if __name__ == '__main__':
    main()
