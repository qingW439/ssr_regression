#!/usr/bin/env python3
"""Finish the logical 4090 asset layout without moving source files."""
import csv
import hashlib
import json
import os
import re
import subprocess
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path('/root/autodl-tmp/rankup_project')
E = ROOT / '01_EmoBank'
M = ROOT / '06_Management'
C = ROOT / 'm1_clean_final'
REPORTS = ROOT / 'matched/reports'
INV = M / 'inventory'
OLD = REPORTS / 'ASSET_GATES_20261211'
LINKS = []

def link(dst, src, *, replace_wrong=False):
    src, dst = Path(src), Path(dst)
    if not src.exists():
        raise RuntimeError(f'missing source: {src}')
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_symlink():
        if dst.resolve() == src.resolve():
            LINKS.append((src, dst, 'existing'))
            return
        if not replace_wrong:
            raise RuntimeError(f'conflicting link: {dst} -> {dst.resolve()}')
        # Only the three known wrong links created by the previous reorganization.
        allowed = {E/'teachers'/x for x in ('distribution', 'point', 'fused_targets')}
        if dst not in allowed:
            raise RuntimeError(f'unsafe replacement: {dst}')
        dst.unlink()  # unlink the symlink, never its target
    elif dst.exists():
        raise RuntimeError(f'occupied target: {dst}')
    dst.symlink_to(src, target_is_directory=src.is_dir())
    LINKS.append((src, dst, 'created'))

def file_hash(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()

def write_csv(path, fields, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

def read_csv(path):
    with open(path, newline='', encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))

def git(*args):
    return subprocess.check_output(['git', '-C', str(ROOT/'ssr_compare'), *args], text=True).strip()

def main():
    # All source paths and previous file identities are read before changes.
    units = read_csv(INV/'FORMAL_EXPERIMENT_MANIFEST.csv')
    assert len(units) == 540 and len({r['dst'] for r in units}) == 540
    keep = read_csv(OLD/'KEEP_MANIFEST.csv')
    known = {r['absolute_path']: r['sha256'] for r in keep if r.get('sha256')}
    for r in units:
        assert Path(r['src']).is_dir() and Path(r['dst']).resolve() == Path(r['src']).resolve()
    for b in (250, 500, 1000):
        base = C/f'formal/lb{b}/init-uvr_clean/target-gauss'
        assert len(list((base/'teachers').glob('B_s*_f*_j*.npz'))) == 60
        assert len(list((base/'fused').glob('B_s*_f*.npz'))) == 15
        assert len(list((C/f'point_teachers/lb{b}').glob('B_s*_f*_j*.npz'))) == 60

    for name in ('distribution', 'point', 'fused_targets'):
        p = E/'teachers'/name
        if p.is_symlink():
            # Previous script's wrong broad links are the only links removed.
            expected = {
                'distribution': C/'formal/lb250/init-uvr_clean/target-gauss',
                'point': C/'formal/lb500',
                'fused_targets': C/'formal/lb500',
            }[name]
            assert p.resolve() == expected.resolve(), (p, p.resolve())
            p.unlink()
        p.mkdir(parents=True, exist_ok=True)

    teacher_rows = []
    def teacher_file(kind, b, s, f, j, src, dst):
        link(dst, src)
        teacher_rows.append({'kind': kind, 'budget': b, 'seed': s, 'fold': f,
                             'teacher': j, 'source': str(src), 'logical_path': str(dst),
                             'bytes': src.stat().st_size, 'sha256': known.get(str(src), ''),
                             'identity_status': 'known_sha256' if str(src) in known else 'source_path_and_size'})
    for b in (250, 500, 1000):
        base = C/f'formal/lb{b}/init-uvr_clean/target-gauss'
        for s in range(3):
            for f in range(5):
                src = base/'fused'/f'B_s{s}_f{f}.npz'
                dst = E/f'teachers/fused_targets/lb{b}/seed{s}/fold{f}/target.npz'
                teacher_file('distribution_fusion', b, s, f, '', src, dst)
                for j in range(4):
                    src = base/'teachers'/f'B_s{s}_f{f}_j{j}.npz'
                    dst = E/f'teachers/distribution/lb{b}/seed{s}/fold{f}/teacher{j}/predictions.npz'
                    teacher_file('distribution_prediction', b, s, f, j, src, dst)
                    src = C/f'point_teachers/lb{b}/B_s{s}_f{f}_j{j}.npz'
                    dst = E/f'teachers/point/lb{b}/seed{s}/fold{f}/teacher{j}/predictions.npz'
                    teacher_file('point_prediction', b, s, f, j, src, dst)
                    if b == 500:
                        src = C/f'point_teacher_archive/lb500/s{s}/f{f}/j{j}'
                        dst = E/f'teachers/point/lb500/seed{s}/fold{f}/teacher{j}/archive'
                        link(dst, src)
    # 1000 working checkpoints have no proven seed/fold identity.
    link(E/'teachers/point/lb1000/working_weights_unassigned', C/'point_teachers/lb1000')
    link(E/'teachers/point/lb500/formal_archive_source', C/'point_teacher_archive/lb500')
    for p in (OLD/'POINT_TEACHER_RELATIONS.csv', OLD/'ASSET_DEPENDENCY_REPORT.md'):
        if p.exists():
            link(E/'teachers/manifests'/p.name, p)

    link(E/'code/ssr_compare', ROOT/'ssr_compare')
    link(E/'code/ssr_formal', ROOT/'ssr_formal')
    link(E/'data/raw/emobank_source', ROOT/'data/emobank_source')
    link(E/'data/protocol/clean', ROOT/'data/emobank_protocol_v2_clean')
    link(E/'data/splits/frozen', ROOT/'data/emobank_protocol_v2_clean/folds')
    link(E/'results/prior_reports', REPORTS)
    link(E/'logs/matched_250_1000', ROOT/'matched/logs_250_1000')
    link(E/'logs/clean_final', C/'logs')
    link(ROOT/'05_History/external_original/formal', C/'external/formal')
    for p in (OLD/'KEEP_MANIFEST.csv', OLD/'DELETE_CANDIDATES_REVIEW_ONLY.csv'):
        if p.exists():
            link(INV/p.name, p)

    # A file-level inventory of all formal units and their teacher dependencies.
    assets = []
    deps = []
    for r in units:
        src, dst = Path(r['src']), Path(r['dst'])
        cfg = sorted(src.glob('*config*.json'))
        weights = [p for p in src.iterdir() if p.is_file() and p.suffix in ('.pth', '.pt', '.bin', '.safetensors')]
        for p in src.iterdir():
            if not p.is_file():
                continue
            typ = 'weight' if p in weights else 'oof' if p.name == 'oof_predictions.parquet' else 'result' if p.name == 'result.json' else 'config' if 'config' in p.name else 'other'
            assets.append({'dataset': 'EmoBank', 'group': r['group'], 'model': r['model'],
                           'budget': r['budget'], 'seed': r['seed'], 'fold': r['fold'],
                           'asset_type': typ, 'source_path': str(p), 'logical_path': str(dst/p.name),
                           'bytes': p.stat().st_size, 'sha256': known.get(str(p), ''),
                           'source_commit': 'see_result_or_config', 'status': 'exists'})
        b,s,f = map(int, (r['budget'],r['seed'],r['fold']))
        dep_teacher = ''
        dep_fused = ''
        if r['model'] in ('hdtm','pce','hdtd','ths'):
            dep_teacher = str(E/f'teachers/distribution/lb{b}/seed{s}/fold{f}')
            dep_fused = str(E/f'teachers/fused_targets/lb{b}/seed{s}/fold{f}/target.npz')
        if r['model'] == 'hu':
            dep_teacher = str(E/f'teachers/point/lb{b}/seed{s}/fold{f}')
        deps.append({'group': r['group'], 'model': r['model'], 'budget': b, 'seed': s, 'fold': f,
                     'unit_path': str(dst), 'result': str(dst/'result.json'),
                     'oof': str(dst/'oof_predictions.parquet'),
                     'config_files': '|'.join(str(dst/p.name) for p in cfg),
                     'weight_files': '|'.join(str(dst/p.name) for p in weights),
                     'frozen_protocol': str(E/'data/protocol/clean'),
                     'initialization': 'verify_config_per_model',
                     'teacher_predictions': dep_teacher, 'fused_target': dep_fused,
                     'code_identity': 'verify_result_or_config',
                     'dependency_status': 'partial' if not cfg or not weights else 'listed'})
    for r in teacher_rows:
        assets.append({'dataset': 'EmoBank', 'group': 'teacher', 'model': r['kind'],
                       'budget': r['budget'], 'seed': r['seed'], 'fold': r['fold'],
                       'asset_type': r['kind'], 'source_path': r['source'], 'logical_path': r['logical_path'],
                       'bytes': r['bytes'], 'sha256': r['sha256'], 'source_commit': '', 'status': 'exists'})
    for r in keep:
        if r.get('reason') == 'frozen_data_or_shared_initialization':
            p = Path(r['absolute_path'])
            if p.is_file():
                assets.append({'dataset': 'EmoBank_or_shared', 'group': 'protected', 'model': '',
                               'budget': '', 'seed': '', 'fold': '', 'asset_type': r['reason'],
                               'source_path': str(p), 'logical_path': '', 'bytes': p.stat().st_size,
                               'sha256': r['sha256'], 'source_commit': '', 'status': 'exists'})
    write_csv(INV/'ASSET_MANIFEST.csv', list(assets[0]), assets)
    write_csv(INV/'asset_dependencies.csv', list(deps[0]), deps)
    write_csv(E/'teachers/manifests/TEACHER_FILE_MANIFEST.csv', list(teacher_rows[0]), teacher_rows)
    link(E/'manifests/FORMAL_EXPERIMENT_MANIFEST.csv', INV/'FORMAL_EXPERIMENT_MANIFEST.csv')
    link(E/'manifests/ASSET_MANIFEST.csv', INV/'ASSET_MANIFEST.csv')
    link(E/'manifests/asset_dependencies.csv', INV/'asset_dependencies.csv')
    link(E/'manifests/ARCHIVE_GAPS.md', INV/'ARCHIVE_GAPS.md')

    reloc = []
    for src,dst,status in LINKS:
        stat = src.stat()
        reloc.append({'src': str(src), 'dst': str(dst), 'asset_owner': 'EmoBank' if str(dst).startswith(str(E)) else 'project',
                      'bytes': stat.st_size if src.is_file() else '',
                      'sha256_or_identity': known.get(str(src), '') if src.is_file() else 'directory_source_ref',
                      'dependency': 'source_path_preserved', 'compatibility_path': str(src),
                      'action': 'symlink', 'status': status, 'verified': int(dst.resolve() == src.resolve())})
    write_csv(INV/'RELOCATION_MANIFEST.csv', list(reloc[0]), reloc)

    # Recheck frozen files against the prior trusted inventory, not against their new links only.
    frozen = [r for r in keep if r.get('reason') == 'frozen_data_or_shared_initialization'
              and '/data/emobank_protocol_v2_clean/' in r['absolute_path']]
    checks = [(r['absolute_path'], file_hash(r['absolute_path']) == r['sha256']) for r in frozen]
    status = {'timestamp': datetime.now(timezone.utc).isoformat(), 'state': 'ASSET_REORGANIZATION_IN_PROGRESS',
              'emobank_training': 'CLOSED', 'dataset2': 'NOT_STARTED',
              'formal_units': len(units), 'asset_rows': len(assets), 'teacher_file_rows': len(teacher_rows),
              'frozen_checked': len(checks), 'frozen_failed': [p for p,ok in checks if not ok],
              'git_commit_before': git('rev-parse','--short','HEAD')}
    (M/'task_state/ASSET_REORGANIZATION_STATE.json').write_text(json.dumps(status,indent=2),encoding='utf-8')
    (M/'git_records/WORKTREE_STATUS.txt').write_text(git('worktree','list')+'\n\n'+git('status','--short')+'\n',encoding='utf-8')
    print(json.dumps({k:status[k] for k in ('formal_units','asset_rows','teacher_file_rows','frozen_checked','frozen_failed')},indent=2))

if __name__ == '__main__':
    main()
