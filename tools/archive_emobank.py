#!/usr/bin/env python3
"""Build an evidence based CPU archive from existing EmoBank artifacts."""
import csv
import hashlib
import importlib.util
import json
import shutil
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path('/root/autodl-tmp/rankup_project')
E = ROOT / '01_EmoBank'
REPO = E / 'code/ssr_compare'
OUT = REPO / 'reports/emobank'
MAN = REPO / 'manifests/emobank'
SERVER = E / 'results'
INV = ROOT / '06_Management/inventory'
OUT.mkdir(parents=True, exist_ok=True)
MAN.mkdir(parents=True, exist_ok=True)
SERVER.mkdir(parents=True, exist_ok=True)

spec = importlib.util.spec_from_file_location('compare', REPO/'tools/compare_results.py')
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

MAIN = [('supervised_mlp','Supervised-MLP'),('aan','AAN'),('mean_teacher','Mean Teacher'),
        ('rankup_rda_uvr','RankUp+RDA-UVR'),('hpl_uvr','HPL-UVR'),
        ('ssr_rcus_uvr','SSR-RCUS-UVR'),('hs','H-S'),('hdtm','HDT-M')]
ABL = [('hu','H-U'),('ths','T-HS'),('hdtd','HDT-D')]
EXT = [('pce','P-CE')]
MODELS = [('main',*x) for x in MAIN]+[('ablation',*x) for x in ABL]+[('extension',*x) for x in EXT]
MISSING = {('main','supervised_mlp',250,0,0),('main','ssr_rcus_uvr',250,0,0)}
METRICS = ('mae','ccc','pearson','srcc','r2')

def write_csv(path, rows, columns=None):
    rows = list(rows)
    columns = columns or (list(rows[0]) if rows else ['record'])
    with path.open('w', newline='', encoding='utf-8') as h:
        w = csv.DictWriter(h, fieldnames=columns, extrasaction='ignore', lineterminator='\n')
        w.writeheader(); w.writerows(rows)
    shutil.copy2(path, SERVER/path.name)

def read_csv(path):
    with path.open(newline='',encoding='utf-8-sig') as h:
        return list(csv.DictReader(h))

def hash_file(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1<<20),b''): h.update(block)
    return h.hexdigest()

fold_rows=[]; seed_rows=[]; ledger=[]; complete=[]; gaps=[]; configs=[]
for group,key,name in MODELS:
    for budget in (250,500,1000):
        seed_metrics=[]
        for seed in range(3):
            frames=[]
            for fold in range(5):
                path=E/'experiments'/group/key/f'lb{budget}'/f'seed{seed}'/f'fold{fold}'
                result=path/'result.json'; oof=path/'oof_predictions.parquet'
                weight_files=[]
                if path.is_dir():
                    weight_files=[x for x in path.iterdir() if x.is_file() and x.suffix in ('.pth','.pt','.bin','.safetensors')]
                status='complete' if result.is_file() and oof.is_file() else 'missing_original_result_or_oof'
                if (group,key,budget,seed,fold) in MISSING: status='missing_original_unit'
                record={'group':group,'model':key,'budget':budget,'seed':seed,'fold':fold,
                        'status':status,'result_path':str(result) if result.is_file() else '',
                        'oof_path':str(oof) if oof.is_file() else '',
                        'weight_paths':'|'.join(map(str,weight_files)),
                        'weight_count':len(weight_files),'code_commit':'66356161652df2115e7d7b3e63255ac89f171f95'}
                ledger.append(record)
                if status!='complete':
                    gaps.append({'asset':'formal_unit','model':key,'budget':budget,'seed':seed,'fold':fold,
                                 'issue':status,'host':'westc:24569','action':'original recovery or restricted later retraining'})
                    continue
                r=json.loads(result.read_text())
                if isinstance(r.get('config'),dict): configs.append({'group':group,'model':key,'budget':budget,'seed':seed,'fold':fold,**r['config']})
                fm=r.get('metrics') or {}
                fr={'group':group,'model':key,'budget':budget,'seed':seed,'fold':fold,'which':'final','result_path':str(result)}
                for metric in METRICS:
                    fr[metric]=fm.get(metric)
                    for dim in 'VAD': fr[f'{dim}_{metric}']=(fm.get('per_dim') or {}).get(dim,{}).get(metric)
                fold_rows.append(fr)
                df=pd.read_parquet(oof)
                if all(f'raw_{d}' in df for d in 'VAD'):
                    df=df.rename(columns={f'raw_{d}':f'p_{d}' for d in 'VAD'})
                frames.append(df)
            if len(frames)!=5: continue
            x=pd.concat(frames,ignore_index=True)
            y=x[[f'y_{d}' for d in 'VAD']].to_numpy(float)
            p=x[[f'p_{d}' for d in 'VAD']].to_numpy(float)
            macro,per=mod.metrics(y,p)
            rec={'group':group,'model':key,'budget':budget,'seed':seed,'folds':5,'n_predictions':len(x),'which':'final'}
            for metric in METRICS:
                rec[metric]=macro[metric]
                for dim in 'VAD': rec[f'{dim}_{metric}']=per[dim][metric]
            seed_rows.append(rec);seed_metrics.append(rec)
        if len(seed_metrics)==3:
            rec={'group':group,'model':key,'name':name,'budget':budget,'which':'final','n_seeds':3,'folds_per_seed':5,'asset_status':'complete'}
            for metric in METRICS:
                for prefix in ('', 'V_','A_','D_'):
                    values=[r[prefix+metric] for r in seed_metrics]
                    rec[prefix+metric+'_mean']=float(np.mean(values))
                    rec[prefix+metric+'_sd']=float(np.std(values,ddof=1))
            complete.append(rec)

write_csv(OUT/'fold_results.csv',fold_rows)
write_csv(OUT/'seed_results.csv',seed_rows)
write_csv(OUT/'experiment_ledger.csv',ledger)
write_csv(OUT/'main_comparison.csv',[r for r in complete if r['group']=='main'])
write_csv(OUT/'ablation_results.csv',[r for r in complete if r['group'] in ('main','ablation') and r['model'] in ('hs','hu','ths','hdtd','hdtm')])
write_csv(OUT/'extension_results.csv',[r for r in complete if r['group']=='extension'])
dimension=[]
for r in complete:
    for dim in 'VAD':
        item={k:r[k] for k in ('group','model','budget','which','n_seeds','asset_status')}
        item['dimension']=dim
        for m in METRICS:
            item[m+'_mean']=r[f'{dim}_{m}_mean']; item[m+'_sd']=r[f'{dim}_{m}_sd']
        dimension.append(item)
write_csv(OUT/'dimension_results.csv',dimension)

historical=SERVER/'main_eight_250_500_1000.csv'
shutil.copy2(historical,OUT/'historical_main_24.csv')
historical_mech=SERVER/'mechanism_five_250_500_1000.csv'
shutil.copy2(historical_mech,OUT/'historical_mechanism_15.csv')
historical_ext=SERVER/'pce_extension_250_500_1000.csv'
shutil.copy2(historical_ext,OUT/'historical_extension_3.csv')
base=read_csv(SERVER/'main_eight_250_500_1000_base.csv')
final_hist=read_csv(historical)
readout=[]
for row in final_hist+base:
    readout.append({'model':row['model'],'budget':row['budget'],'which':row['which'],
                    'mae_mean':row['mae_mean'],'ccc_mean':row['ccc_mean'],
                    'source_status':'historical_24' if row['which']=='final' else 'historical_base'})
write_csv(OUT/'readout_comparison.csv',readout)
eff=[{'model':r['model'],'budget':r['budget'],'mae_mean':r['mae_mean'],
      'status':'current_complete_15_units'} for r in complete if r['group']=='main']
write_csv(OUT/'data_efficiency.csv',eff)
cost=[]
for r in configs:
    item={k:r.get(k,'') for k in ('group','model','budget','seed','fold','steps','batch_size','lr','readout_steps','readout_lr')}
    item.update({'parameter_count':'','teacher_gpu_seconds':'','student_gpu_seconds':'',
                 'cost_status':'runtime_and_parameter_count_not_recorded_in_result_config'})
    cost.append(item)
write_csv(OUT/'training_cost.csv',cost)

source_assets=read_csv(INV/'ASSET_MANIFEST.csv')
for row in source_assets:
    logical=Path(row.get('logical_path',''))
    row['canonical_path']=str(logical.resolve()) if logical.exists() else ''
    row['path_status']='present' if logical.exists() else 'missing'
    if row.get('group')=='main' and row.get('model') in ('supervised_mlp','ssr_rcus_uvr') and row.get('budget')=='250' and row.get('seed')=='0' and row.get('fold')=='0':
        row['status']='missing_original_unit'
write_csv(MAN/'ASSET_MANIFEST.csv',source_assets)
deps=read_csv(INV/'asset_dependencies.csv')
for row in deps:
    row['current_unit_exists']='1' if Path(row.get('unit_path','')).exists() else '0'
    if row.get('group')=='main' and row.get('model') in ('supervised_mlp','ssr_rcus_uvr') and row.get('budget')=='250' and row.get('seed')=='0' and row.get('fold')=='0':
        row['dependency_status']='missing_original_unit'
write_csv(MAN/'asset_dependencies.csv',deps)
formal=read_csv(INV/'FORMAL_EXPERIMENT_MANIFEST.csv')
for row in formal:
    row['src_exists']='1' if Path(row.get('src','')).exists() else '0'
    row['linked']='1' if Path(row.get('dst','')).exists() else '0'
    row['current_path']=str(Path(row['dst']).resolve()) if Path(row.get('dst','')).exists() else ''
    if row.get('group')=='main' and row.get('model') in ('supervised_mlp','ssr_rcus_uvr') and row.get('budget')=='250' and row.get('seed')=='0' and row.get('fold')=='0':
        row['src_exists']='0'; row['linked']='0'
write_csv(MAN/'FORMAL_EXPERIMENT_MANIFEST.csv',formal)

gaps.extend([
 {'asset':'HPL-UVR weights','model':'hpl_uvr','budget':'250/500','issue':'30 local checkpoints absent','host':'westc:24569','action':'record only'},
 {'asset':'distribution teacher checkpoints','issue':'fold weights not located; 180 predictions and 45 fused outputs retained','host':'westc:24569','action':'record only'},
 {'asset':'point teacher weights','budget':'250','issue':'not located','host':'westc:24569','action':'record only'},
 {'asset':'250 ablation/extension weights','budget':'250','issue':'60 units remain on westb:18174','host':'westb:18174','action':'do not move'},
 {'asset':'AAN Base','model':'aan','issue':'no independent Base metrics','host':'westc:24569','action':'record only'},
 {'asset':'training cost','issue':'parameter counts and GPU duration not recorded in the available result config; training_cost.csv preserves observed steps/batch and leaves cost fields empty','host':'westc:24569','action':'record only'},
])
write_csv(OUT/'archive_gaps.csv',gaps)
manifest={'created_utc':datetime.now(timezone.utc).isoformat(),'code_commit_before_archive':'66356161652df2115e7d7b3e63255ac89f171f95',
          'host':'westc:24569','repo':str(REPO),'dataset_root':str(E),
          'historical_24_sha256':hash_file(historical),
          'current_main_complete_combinations':len([r for r in complete if r['group']=='main']),
          'formal_units_expected':540,'formal_units_current':sum(r['status']=='complete' for r in ledger),
          'missing_units':['supervised_mlp_b250_s0_f0','rcus_uvr_b250_s0_f0'],
          '250_clean_labels_sha256':{f'lb250_s{s}':hash_file(E/f'data/emobank_protocol_v2_clean/labeled/lb250_s{s}.parquet') for s in range(3)},
          'other_host_labels':'westb:18174 clean 250 labels have matching SHA256',
          'large_weights':'server only; see ASSET_MANIFEST.csv'}
(MAN/'reproducibility_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
shutil.copy2(MAN/'reproducibility_manifest.json',SERVER/'reproducibility_manifest.json')
print(json.dumps({'ledger':len(ledger),'complete_units':manifest['formal_units_current'],
                  'main_complete_combinations':manifest['current_main_complete_combinations'],
                  'seed_rows':len(seed_rows),'fold_rows':len(fold_rows),'gaps':len(gaps)},indent=2))
