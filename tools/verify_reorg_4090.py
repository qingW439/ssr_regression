#!/usr/bin/env python3
"""CPU/read-only acceptance checks for the logical EmoBank archive."""
import csv
import json
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

import torch

R = Path('/root/autodl-tmp/rankup_project')
E = R/'01_EmoBank'
I = R/'06_Management/inventory'

def rows(path):
    with open(path, newline='', encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))

def check():
    units = rows(I/'FORMAL_EXPERIMENT_MANIFEST.csv')
    deps = rows(I/'asset_dependencies.csv')
    assets = rows(I/'ASSET_MANIFEST.csv')
    issues=[]
    counts=Counter()
    weightless=defaultdict(list)
    for r in units:
        d=Path(r['dst'])
        if not d.is_symlink() or d.resolve()!=Path(r['src']).resolve():
            issues.append(f'unit_link:{d}')
        for n in ('result.json','oof_predictions.parquet'):
            if not (d/n).is_file():
                issues.append(f'missing:{d/n}')
        weights=[p for p in d.iterdir() if p.is_file() and p.suffix in ('.pth','.pt','.bin','.safetensors')]
        if not weights:
            weightless[(r['model'],r['budget'])].append((r['seed'],r['fold']))
        else:
            counts['units_with_weight']+=1
        counts[r['group']]+=1
    for b in (250,500,1000):
        for s in range(3):
            for f in range(5):
                fp=E/f'teachers/fused_targets/lb{b}/seed{s}/fold{f}/target.npz'
                if not fp.is_file(): issues.append(f'fused:{fp}')
                for j in range(4):
                    for kind in ('distribution','point'):
                        p=E/f'teachers/{kind}/lb{b}/seed{s}/fold{f}/teacher{j}/predictions.npz'
                        if not p.is_file(): issues.append(f'teacher:{p}')
                    if b==500:
                        d=E/f'teachers/point/lb500/seed{s}/fold{f}/teacher{j}/archive'
                        for n in ('base.pth','readout.pth','ARCHIVE_MANIFEST.json'):
                            if not (d/n).is_file(): issues.append(f'point_archive:{d/n}')
    models={}
    for key in ('hs','hdtm'):
        p=E/f'experiments/main/{key}/lb500/seed0/fold0/base.pth'
        obj=torch.load(p,map_location='cpu',weights_only=False)
        models[key]={'path':str(p),'type':type(obj).__name__,'keys':len(obj) if hasattr(obj,'__len__') else None}
        del obj
    result_file=E/'results/REORGANIZED_RESULT_VALIDATION.json'
    results=json.loads(result_file.read_text()) if result_file.is_file() else {}
    if not (results.get('main_rows')==24 and results.get('main_matches_prior') and not results.get('main_contains_srv')):
        issues.append('official_results')
    for p in (I/'ASSET_MANIFEST.csv',I/'asset_dependencies.csv',I/'ARCHIVE_GAPS.md',I/'RELOCATION_MANIFEST.csv'):
        if not p.is_file(): issues.append(f'manifest:{p}')
    status=json.loads((R/'06_Management/task_state/ASSET_REORGANIZATION_STATE.json').read_text())
    if status['frozen_failed']: issues.append('frozen_hash')
    ps=subprocess.check_output(['ps','-eo','args'],text=True)
    training=[line for line in ps.splitlines() if any(x in line for x in ('run_1000_queue','train_hdt','train_matched','run_phase2.py --execute','run_clean_core.py --execute'))]
    if training: issues.append('training_process')
    report={'unit_counts':dict(counts),'weightless_units':{f'{a}_{b}':len(v) for (a,b),v in sorted(weightless.items())},
            'asset_rows':len(assets),'dependency_rows':len(deps),'cpu_load':models,
            'official_results':results,'frozen_files_verified':status['frozen_checked'],
            'training_processes':training,'issues':issues,'pass':not issues}
    (I/'REORGANIZATION_ACCEPTANCE.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps({k:report[k] for k in ('unit_counts','weightless_units','asset_rows','dependency_rows','frozen_files_verified','issues','pass')},indent=2))

if __name__=='__main__':
    check()
