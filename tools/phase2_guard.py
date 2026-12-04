"""Read-only checks for Phase 2 cache reuse and T-HS student completion."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

DIMS = ('V', 'A', 'D')
ROOT = Path('/root/autodl-tmp/rankup_project/m1_clean_final')


def point_cache_path(P, j):
    return ROOT / 'point_teachers' / f'lb{P.budget}' / f'B_s{P.seed}_f{P.fold}_j{j}.npz'


def target_path(P, kind):
    folder = ROOT / 'targets' / kind
    if P.budget != 500:
        folder = folder / f'lb{P.budget}'
    return folder / f'B_s{P.seed}_f{P.fold}.npz'


def point_cache_valid(P, j):
    p = point_cache_path(P, j)
    if not p.is_file():
        return False
    try:
        tr, ho, _ = P.teacher_unit(j)
        with np.load(p, allow_pickle=True) as z:
            if (int(z['seed']), int(z['fold']), int(z['j']), int(z['steps'])) != (P.seed, P.fold, j, 3200):
                return False
            if list(map(str, z['u_ids'])) != P.load_u_ids():
                return False
            if set(map(str, z['train_ids'])) != set(tr['id']) or set(map(str, z['hold_ids'])) != set(ho['id']):
                return False
            for key, shape in [('u_pred', (len(P.load_u_ids()), 3)), ('hold_pred', (len(ho), 3)), ('hold_y', (len(ho), 3))]:
                a = np.asarray(z[key])
                if a.shape != shape or not np.isfinite(a).all():
                    return False
            if not np.allclose(z['hold_y'], ho[['V_norm','A_norm','D_norm']].to_numpy(), atol=1e-6):
                return False
        return True
    except Exception:
        return False



def hist_teacher_valid(P, j):
    path = P.teacher_path(j)
    if not path.is_file():
        return False
    try:
        tr, ho, _ = P.teacher_unit(j)
        with np.load(path, allow_pickle=True) as z:
            if int(z['budget']) != P.budget or str(z['u_ids_sha256']) != P.u_ids_sha256():
                return False
            if list(map(str,z['u_ids'])) != P.load_u_ids():
                return False
            if set(map(str,z['train_ids'])) != set(tr['id']) or set(map(str,z['hold_ids'])) != set(ho['id']):
                return False
            if not np.allclose(z['hold_y'],ho[['V_norm','A_norm','D_norm']].to_numpy(),atol=1e-6):
                return False
            prob, val = np.asarray(z['u_probs']), np.asarray(z['u_pred'])
            if prob.shape != (len(P.load_u_ids()),3,20) or val.shape != (len(P.load_u_ids()),3):
                return False
            if not np.isfinite(prob).all() or not np.isfinite(val).all():
                return False
            if (prob < 0).any() or not np.allclose(prob.sum(-1),1,atol=1e-3):
                return False
        return True
    except Exception:
        return False


def fused_valid(P):
    p = P.fused_path()
    if not p.is_file():
        return False
    try:
        with np.load(p, allow_pickle=True) as z:
            u_ids = P.load_u_ids()
            if int(z['budget']) != P.budget or str(z['u_ids_sha256']) != P.u_ids_sha256():
                return False
            if list(map(str, z['u_ids'])) != u_ids:
                return False
            value = np.asarray(z['u_value_mean'])
            if value.shape != (len(u_ids), 3) or not np.isfinite(value).all():
                return False
            probs = np.asarray(z['u_probs'])
            if probs.shape[:2] != value.shape or not np.isfinite(probs).all():
                return False
        teacher_probs, teacher_values = [], []
        for j in range(4):
            t = P.teacher_path(j)
            if not hist_teacher_valid(P, j):
                return False
            with np.load(t, allow_pickle=True) as z:
                if int(z['budget']) != P.budget or str(z['u_ids_sha256']) != P.u_ids_sha256():
                    return False
                if list(map(str, z['u_ids'])) != u_ids:
                    return False
                prob, val = np.asarray(z['u_probs']), np.asarray(z['u_pred'])
                if prob.shape != (len(u_ids),3,20) or val.shape != value.shape:
                    return False
                if not np.isfinite(prob).all() or not np.isfinite(val).all():
                    return False
                if (prob < 0).any() or not np.allclose(prob.sum(-1),1,atol=1e-3):
                    return False
                teacher_probs.append(prob)
                teacher_values.append(val)
        mean_value = np.stack(teacher_values).mean(0)
        mean_prob = np.stack(teacher_probs).mean(0)
        mean_prob = mean_prob / mean_prob.sum(-1,keepdims=True)
        return np.allclose(value,mean_value,atol=1e-6) and np.allclose(probs,mean_prob,atol=1e-6)
    except Exception:
        return False


def target_valid(P, kind):
    p = target_path(P, kind)
    if not p.is_file():
        return False
    try:
        with np.load(p, allow_pickle=True) as z:
            if (int(z['seed']), int(z['fold']), str(z['source'])) != (P.seed, P.fold, kind):
                return False
            u_ids = P.load_u_ids()
            if list(map(str, z['u_ids'])) != u_ids:
                return False
            raw = np.asarray(z['target_raw'])
            if raw.shape != (len(u_ids), 3) or not np.isfinite(raw).all():
                return False
            if (raw < 0).any() or (raw > 1).any():
                return False
        if kind == 'hist':
            if not fused_valid(P):
                return False
            with np.load(P.fused_path(), allow_pickle=True) as f:
                source = np.asarray(f['u_value_mean'], dtype=np.float32)
        elif kind == 'point':
            vals = []
            for j in range(4):
                if not point_cache_valid(P, j):
                    return False
                with np.load(point_cache_path(P, j), allow_pickle=True) as t:
                    vals.append(np.asarray(t['u_pred'], dtype=np.float32))
            source = np.stack(vals).mean(0)
        else:
            return False
        return np.array_equal(raw, np.clip(source, 0, 1))
    except Exception:
        return False


def hu_student_valid(P):
    """Validate the budget-separated point-target H-U student."""
    from clean_status import check_run
    d = P.student_dir('hu')
    if not target_valid(P, 'point') or not fused_valid(P):
        return False
    if any(not point_cache_valid(P, j) for j in range(4)):
        return False
    if check_run(P, 'hu'):
        return False
    try:
        rep = json.loads((d / 'result.json').read_text())
        cfg = rep['config']
        if (rep.get('arm'), rep.get('seed'), rep.get('fold')) != ('hu', P.seed, P.fold):
            return False
        if cfg.get('targets') != str(target_path(P, 'point')) or cfg.get('out_dir') != str(d):
            return False
        if rep.get('lambda_u') != 0.25 or rep.get('objective') != 'ce':
            return False
        if [x.get('step') for x in rep.get('train_log', [])] != list(range(400, 3201, 400)):
            return False
        for name in ('base.pth', 'readout.pth'):
            ck = torch.load(d / name, map_location='cpu', weights_only=False)
            if (ck.get('arm'), ck.get('seed'), ck.get('fold')) != ('hu', P.seed, P.fold):
                return False
            if not isinstance(ck.get('model'), dict) or not ck['model']:
                return False
            if any(torch.is_tensor(v) and not torch.isfinite(v).all() for v in ck['model'].values()):
                return False
        return True
    except Exception:
        return False


def ths_student_valid(P):
    d = P.student_dir('ths')
    if not target_valid(P, 'hist'):
        return False
    rj, oof = d / 'result.json', d / 'oof_predictions.parquet'
    if not rj.is_file() or not oof.is_file():
        return False
    try:
        rep = json.loads(rj.read_text())
        if (rep.get('arm'), rep.get('target_arm'), int(rep['seed']), int(rep['fold'])) != ('raw', 'raw', P.seed, P.fold):
            return False
        config = rep['config']
        expected = {'arm':'raw', 'budget':P.budget, 'seed':P.seed, 'fold':P.fold,
                    'steps':3200, 'batch_size':16, 'lr':1e-5,
                    'weight_decay':5e-4, 'layer_decay':0.75, 'lambda_u':0.25,
                    'readout_steps':96, 'readout_lr':5e-6, 'readout_wd':0.01,
                    'device':'cuda', 'targets':str(target_path(P, 'hist')),
                    'out_dir':str(d)}
        if any(config.get(k) != v for k, v in expected.items()):
            return False
        tr, ho = P.student_unit()
        df = pd.read_parquet(oof)
        if len(df) != len(ho) or not df['id'].is_unique or list(map(str,df['id'])) != list(ho['id']):
            return False
        for i, dim in enumerate(DIMS):
            y = df[f'y_{dim}'].to_numpy()
            pred = df[f'raw_{dim}'].to_numpy()
            if not np.isfinite(y).all() or not np.isfinite(pred).all():
                return False
            if not np.allclose(y, ho[f'{dim}_norm'].to_numpy(), atol=1e-6):
                return False
        y = df[[f'y_{x}' for x in DIMS]].to_numpy()
        pred = df[[f'raw_{x}' for x in DIMS]].to_numpy()
        mae = float(np.mean(np.abs(y-pred).mean(axis=0)*4))
        ccc = float(np.mean([2*((pred[:,i]-pred[:,i].mean())*(y[:,i]-y[:,i].mean())).mean() /
                            (pred[:,i].var()+y[:,i].var()+(pred[:,i].mean()-y[:,i].mean())**2+1e-12)
                            for i in range(3)]))
        if abs(mae-rep['metrics']['mae']) > 1e-6 or abs(ccc-rep['metrics']['ccc']) > 1e-6:
            return False
        for name, key in [('base.pth','steps'),('readout.pth','readout_steps')]:
            ck = torch.load(d / name, map_location='cpu', weights_only=False)
            if (ck.get('arm'), int(ck['seed']), int(ck['fold'])) != ('raw', P.seed, P.fold):
                return False
            if int(ck[key]) != expected[key]:
                return False
            if not ck.get('model') or any(not torch.isfinite(v).all() for v in ck['model'].values() if torch.is_tensor(v)):
                return False
        return True
    except Exception:
        return False


def hu_archives_valid(budget=500):
    base = ROOT / 'point_teacher_archive' / f'lb{budget}'
    for s in range(3):
        for f in range(5):
            for j in range(4):
                d = base / f's{s}' / f'f{f}' / f'j{j}'
                manifest = d / 'ARCHIVE_MANIFEST.json'
                if not manifest.is_file():
                    return False
                try:
                    doc = json.loads(manifest.read_text())
                    if (int(doc['budget']), int(doc['seed']), int(doc['fold']), int(doc['j'])) != (budget, s, f, j):
                        return False
                    cache = point_cache_path(type('Unit', (), {'budget':budget,'seed':s,'fold':f})(), j)
                    if Path(doc['cache']) != cache or _sha256(cache) != doc['cache_sha256']:
                        return False
                    if doc.get('recovery') == 'deterministic_retrain':
                        reproduced = Path(doc['reproduced_cache'])
                        if (not reproduced.is_file() or _sha256(reproduced) != doc['reproduced_cache_sha256']
                                or doc.get('prediction_arrays_exact') is not True):
                            return False
                        if not _npz_exact(cache, reproduced):
                            return False
                    if len(doc['files']) != 2:
                        return False
                    for entry in doc['files']:
                        p = Path(entry['path'])
                        if p.parent != d or p.name not in ('base.pth','readout.pth'):
                            return False
                        if p.stat().st_size != int(entry['bytes']) or _sha256(p) != entry['sha256']:
                            return False
                except Exception:
                    return False
    return True


def _sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()



def _npz_exact(a_path, b_path):
    with np.load(a_path, allow_pickle=True) as a, np.load(b_path, allow_pickle=True) as b:
        return set(a.files) == set(b.files) and all(np.array_equal(a[key], b[key]) for key in a.files)


def rankup_valid(P):
    """Validate one clean RankUp fold before skip or acceptance."""
    d = P.student_dir('rankup3d')
    try:
        rep = json.loads((d / 'result.json').read_text())
        df = pd.read_parquet(d / 'oof_predictions.parquet')
        train, hold = P.student_unit()
        init_dir = Path('/root/autodl-tmp/rankup_project/pretrained/roberta-base-uvr-clean')
        init_sha = json.loads((init_dir / 'INIT_MANIFEST.json').read_text())['weight_sha256']
        if (rep.get('model'), rep.get('budget'), rep.get('seed'), rep.get('fold')) != ('RankUp-3D',P.budget,P.seed,P.fold):
            return False
        if (rep.get('n_train'),rep.get('n_hold'),rep.get('n_unlabeled')) != (len(train),len(hold),len(P.load_u_ids())):
            return False
        if rep.get('u_ids_sha256') != P.u_ids_sha256() or rep.get('init_weight_sha256') != init_sha:
            return False
        if rep.get('holdout_evaluations_during_training') != 0:
            return False
        cfg = rep['config']
        expected = {'budget':P.budget,'seed':P.seed,'fold':P.fold,'out':str(d),
                    'pretrain_path':str(init_dir),'p1_steps':3200,'p1_lr':1e-5,
                    'p1_batch_size':16,'steps':160,'batch_size':16,
                    'ulb_batch_size':64,'lr':5e-6,'weight_decay':0.01,
                    'arc_loss_ratio':0.05,'arc_ulb_ratio':1.0,'p_cutoff':0.95,
                    'pl_calib':'local','knn_k':20,'knn_alpha':0.4,
                    'knn_tau':0.1,'knn_c0':0.3,'filter':'gcf',
                    'gcf_views':3,'gcf_tau':0.05,'eval_knn_alpha':0.4,
                    'eval_knn_k':20,'eval_scale':1.2,'ema_decay':0.99,
                    'unsup_warmup':0.4,'ulb_loss_ratio':1.0,
                    'mask_prob':0.15,'dropout':0.1,'device':'cuda'}
        if any(cfg.get(k) != v for k,v in expected.items()):
            return False
        if len(rep['history']) != 5 or any('mae' in row or 'ccc' in row for row in rep['history']):
            return False
        if len(df) != len(hold) or list(map(str,df['id'])) != list(map(str,hold['id'])):
            return False
        y = df[[f'y_{v}' for v in DIMS]].to_numpy()
        if not np.allclose(y,hold[[f'{v}_norm' for v in DIMS]].to_numpy(),atol=1e-6):
            return False
        for key,metrics_key in [('raw','metrics'),('p1','p1_metrics')]:
            x = df[[f'{key}_{v}' for v in DIMS]].to_numpy()
            if not np.isfinite(x).all():
                return False
            mae = float(np.mean(np.abs(x-y).mean(0)*4))
            ccc = float(np.mean([2*((x[:,i]-x[:,i].mean())*(y[:,i]-y[:,i].mean())).mean() /
                                 (x[:,i].var()+y[:,i].var()+(x[:,i].mean()-y[:,i].mean())**2+1e-12)
                                 for i in range(3)]))
            if abs(mae-rep[metrics_key]['mae'])>1e-6 or abs(ccc-rep[metrics_key]['ccc'])>1e-6:
                return False
        for name,phase in [('p1.pth','p1'),('final.pth','final')]:
            ck=torch.load(d/name,map_location='cpu',weights_only=False)
            if (ck.get('phase'),ck.get('budget'),ck.get('seed'),ck.get('fold')) != (phase,P.budget,P.seed,P.fold):
                return False
            if ck.get('init_weight_sha256') != init_sha or ck.get('p1_steps') != 3200:
                return False
            if phase == 'final' and ck.get('steps') != 160:
                return False
            if not ck.get('model') or any(not torch.isfinite(v).all() for v in ck['model'].values() if torch.is_tensor(v)):
                return False
        return True
    except Exception:
        return False


def aan_valid(P):
    """Validate one clean AAN fold, including protocol and checkpoint identity."""
    d = P.student_dir('aan')
    try:
        rep = json.loads((d / 'result.json').read_text())
        df = pd.read_parquet(d / 'oof_predictions.parquet')
        tr, ho = P.student_unit()
        init = Path('/root/autodl-tmp/rankup_project/pretrained/roberta-base-uvr-clean')
        init_sha = json.loads((init / 'INIT_MANIFEST.json').read_text())['weight_sha256']
        if (rep.get('budget'), rep.get('seed'), rep.get('fold')) != (P.budget,P.seed,P.fold):
            return False
        if (rep.get('n_train'),rep.get('n_hold')) != (len(tr),len(ho)):
            return False
        if rep.get('u_ids_sha256') != P.u_ids_sha256() or rep.get('init_weight_sha256') != init_sha:
            return False
        cfg = rep['config']
        expected = {'budget':P.budget,'seed':P.seed,'fold':P.fold,'out_dir':str(d),
                    'steps':3200,'batch_size':16,'lr':1e-5,'weight_decay':5e-4,
                    'layer_decay':0.75,'aux_weight':0.1,'readout_steps':96,
                    'readout_lr':5e-6,'readout_wd':0.01,'device':'cuda'}
        if any(cfg.get(k) != v for k,v in expected.items()):
            return False
        if len(rep['train_log']) != 8 or [x.get('step') for x in rep['train_log']] != list(range(400,3201,400)):
            return False
        if len(df) != len(ho) or list(map(str,df['id'])) != list(map(str,ho['id'])) or not df['id'].is_unique:
            return False
        if not all(df['fold'] == P.fold):
            return False
        y = df[[f'y_{v}' for v in DIMS]].to_numpy()
        if not np.allclose(y,ho[[f'{v}_norm' for v in DIMS]].to_numpy(),atol=1e-6):
            return False
        for prefix, key in [('base','base_metrics'),('raw','metrics')]:
            x = df[[f'{prefix}_{v}' for v in DIMS]].to_numpy()
            if not np.isfinite(x).all():
                return False
            mae = float(np.mean(np.abs(x-y).mean(0)*4))
            ccc = float(np.mean([2*((x[:,i]-x[:,i].mean())*(y[:,i]-y[:,i].mean())).mean() /
                                 (x[:,i].var()+y[:,i].var()+(x[:,i].mean()-y[:,i].mean())**2+1e-12)
                                 for i in range(3)]))
            if abs(mae-rep[key]['mae'])>1e-6 or abs(ccc-rep[key]['ccc'])>1e-6:
                return False
        for name in ('base.pth','readout.pth'):
            ck=torch.load(d/name,map_location='cpu',weights_only=False)
            if (ck.get('budget'),ck.get('seed'),ck.get('fold'),ck.get('init_weight_sha256')) != (P.budget,P.seed,P.fold,init_sha):
                return False
            if not ck.get('model') or any(not torch.isfinite(v).all() for v in ck['model'].values() if torch.is_tensor(v)):
                return False
        return True
    except Exception:
        return False


def shallow_valid(P, arm):
    """Validate clean six-layer supervised/UUL student provenance and OOF."""
    if arm not in ('sup6','uul6'):
        return False
    d=P.student_dir(arm)
    try:
        rep=json.loads((d/'result.json').read_text())
        df=pd.read_parquet(d/'oof_predictions.parquet')
        tr,ho=P.student_unit()
        init=Path('/root/autodl-tmp/rankup_project/pretrained/roberta-base-uvr-clean')
        init_sha=json.loads((init/'INIT_MANIFEST.json').read_text())['weight_sha256']
        target=target_path(P,'point') if arm=='uul6' else None
        if target is not None and not target_valid(P,'point'):
            return False
        target_sha=_sha256(target) if target is not None else None
        if (rep.get('arm'),rep.get('budget'),rep.get('seed'),rep.get('fold'),rep.get('n_layers')) != (arm,P.budget,P.seed,P.fold,6):
            return False
        if (rep.get('n_train'),rep.get('n_hold'),rep.get('n_unlabeled')) != (len(tr),len(ho),len(P.load_u_ids())):
            return False
        if (rep.get('u_ids_sha256'),rep.get('init_weight_sha256'),rep.get('target_sha256')) != (P.u_ids_sha256(),init_sha,target_sha):
            return False
        cfg=rep['config']
        expected={'arm':arm,'budget':P.budget,'seed':P.seed,'fold':P.fold,
                  'out_dir':str(d),'targets':str(target) if target is not None else None,
                  'n_layers':6,'steps':3200,'batch_size':16,'lr':1e-5,
                  'weight_decay':5e-4,'layer_decay':0.75,'lambda_u':0.25,
                  'readout_steps':96,'readout_lr':5e-6,'readout_wd':0.01,'device':'cuda'}
        if any(cfg.get(k)!=v for k,v in expected.items()):
            return False
        if len(rep['train_log'])!=8 or [x.get('step') for x in rep['train_log']] != list(range(400,3201,400)):
            return False
        if len(df)!=len(ho) or list(map(str,df['id']))!=list(map(str,ho['id'])) or not df['id'].is_unique or not all(df['fold']==P.fold):
            return False
        y=df[[f'y_{v}' for v in DIMS]].to_numpy()
        if not np.allclose(y,ho[[f'{v}_norm' for v in DIMS]].to_numpy(),atol=1e-6):
            return False
        for prefix,key in [('base','base_metrics'),('raw','metrics')]:
            x=df[[f'{prefix}_{v}' for v in DIMS]].to_numpy()
            if not np.isfinite(x).all():
                return False
            mae=float(np.mean(np.abs(x-y).mean(0)*4))
            ccc=float(np.mean([2*((x[:,i]-x[:,i].mean())*(y[:,i]-y[:,i].mean())).mean() /
                               (x[:,i].var()+y[:,i].var()+(x[:,i].mean()-y[:,i].mean())**2+1e-12)
                               for i in range(3)]))
            if abs(mae-rep[key]['mae'])>1e-6 or abs(ccc-rep[key]['ccc'])>1e-6:
                return False
        for name in ('base.pth','readout.pth'):
            ck=torch.load(d/name,map_location='cpu',weights_only=False)
            identity=(ck.get('arm'),ck.get('budget'),ck.get('seed'),ck.get('fold'),ck.get('n_layers'),
                      ck.get('init_weight_sha256'),ck.get('u_ids_sha256'),ck.get('target_sha256'))
            if identity!=(arm,P.budget,P.seed,P.fold,6,init_sha,P.u_ids_sha256(),target_sha):
                return False
            if not ck.get('model') or any(not torch.isfinite(v).all() for v in ck['model'].values() if torch.is_tensor(v)):
                return False
        return True
    except Exception:
        return False


def hpl_valid(P):
    """Validate clean HPL fold and its encoder/uncertainty/readout assets."""
    d=P.student_dir('hpl')
    try:
        rep=json.loads((d/'result.json').read_text())
        df=pd.read_parquet(d/'oof_predictions.parquet')
        tr,ho=P.student_unit()
        init=Path('/root/autodl-tmp/rankup_project/pretrained/roberta-base-uvr-clean')
        init_sha=json.loads((init/'INIT_MANIFEST.json').read_text())['weight_sha256']
        if (rep.get('budget'),rep.get('seed'),rep.get('fold'))!=(P.budget,P.seed,P.fold):
            return False
        if (rep.get('n_train'),rep.get('n_hold'),rep.get('n_unlabeled'))!=(len(tr),len(ho),len(P.load_u_ids())):
            return False
        if (rep.get('u_ids_sha256'),rep.get('init_weight_sha256'))!=(P.u_ids_sha256(),init_sha):
            return False
        cfg=rep['config']
        expected={'budget':P.budget,'seed':P.seed,'fold':P.fold,'out_dir':str(d),
                  'steps':3200,'batch_size':16,'lr':1e-5,'fc_lr':1e-4,'unc_lr':1e-4,
                  'weight_decay':5e-4,'layer_decay':0.75,'w_ulb':1.0,'lambda2':1.0,
                  'mask_p':0.15,'inner_every':5,'readout_steps':96,
                  'readout_lr':5e-6,'readout_wd':0.01,'device':'cuda'}
        if any(cfg.get(k)!=v for k,v in expected.items()):
            return False
        if len(rep['train_log'])!=8 or [x.get('step') for x in rep['train_log']]!=list(range(400,3201,400)):
            return False
        if rep.get('strong_tokens_masked',0)<=0:
            return False
        if len(df)!=len(ho) or list(map(str,df['id']))!=list(map(str,ho['id'])) or not df['id'].is_unique or not all(df['fold']==P.fold):
            return False
        y=df[[f'y_{v}' for v in DIMS]].to_numpy()
        if not np.allclose(y,ho[[f'{v}_norm' for v in DIMS]].to_numpy(),atol=1e-6):
            return False
        for prefix,key in [('base','base_metrics'),('raw','metrics')]:
            x=df[[f'{prefix}_{v}' for v in DIMS]].to_numpy()
            if not np.isfinite(x).all():
                return False
            mae=float(np.mean(np.abs(x-y).mean(0)*4))
            ccc=float(np.mean([2*((x[:,i]-x[:,i].mean())*(y[:,i]-y[:,i].mean())).mean() /
                               (x[:,i].var()+y[:,i].var()+(x[:,i].mean()-y[:,i].mean())**2+1e-12)
                               for i in range(3)]))
            if abs(mae-rep[key]['mae'])>1e-6 or abs(ccc-rep[key]['ccc'])>1e-6:
                return False
        for name in ('base.pth','readout.pth'):
            ck=torch.load(d/name,map_location='cpu',weights_only=False)
            if (ck.get('budget'),ck.get('seed'),ck.get('fold'),ck.get('init_weight_sha256'),ck.get('u_ids_sha256'))!=(P.budget,P.seed,P.fold,init_sha,P.u_ids_sha256()):
                return False
            if not ck.get('model') or any(not torch.isfinite(v).all() for v in ck['model'].values() if torch.is_tensor(v)):
                return False
            if name=='base.pth' and (not ck.get('unc') or any(not torch.isfinite(v).all() for v in ck['unc'].values() if torch.is_tensor(v))):
                return False
        return True
    except Exception:
        return False


def rcus_valid(P):
    """Validate clean RCUS ranking fold and both saved weights."""
    d=P.student_dir('rcus')
    try:
        rep=json.loads((d/'result.json').read_text())
        df=pd.read_parquet(d/'oof_predictions.parquet')
        tr,ho=P.student_unit()
        init=Path('/root/autodl-tmp/rankup_project/pretrained/roberta-base-uvr-clean')
        init_sha=json.loads((init/'INIT_MANIFEST.json').read_text())['weight_sha256']
        if (rep.get('budget'),rep.get('seed'),rep.get('fold'))!=(P.budget,P.seed,P.fold):
            return False
        if (rep.get('n_train'),rep.get('n_hold'),rep.get('n_unlabeled'))!=(len(tr),len(ho),len(P.load_u_ids())):
            return False
        if (rep.get('u_ids_sha256'),rep.get('init_weight_sha256'))!=(P.u_ids_sha256(),init_sha):
            return False
        cfg=rep['config']
        expected={'budget':P.budget,'seed':P.seed,'fold':P.fold,'out_dir':str(d),
                  'steps':3200,'batch_size':16,'lr':1e-5,'weight_decay':5e-4,
                  'layer_decay':0.75,'w_u':0.1,'w_r':0.1,'alpha':0.5,'tau':0.95,
                  'readout_steps':96,'readout_lr':5e-6,'readout_wd':0.01,'device':'cuda'}
        if any(cfg.get(k)!=v for k,v in expected.items()):
            return False
        if rep.get('rank_head_params',0)<=0:
            return False
        if len(rep['train_log'])!=8 or [x.get('step') for x in rep['train_log']]!=list(range(400,3201,400)):
            return False
        if any(not 0<=x['mask_frac']<=1 for x in rep['train_log']):
            return False
        if len(df)!=len(ho) or list(map(str,df['id']))!=list(map(str,ho['id'])) or not df['id'].is_unique or not all(df['fold']==P.fold):
            return False
        y=df[[f'y_{v}' for v in DIMS]].to_numpy()
        if not np.allclose(y,ho[[f'{v}_norm' for v in DIMS]].to_numpy(),atol=1e-6):
            return False
        for prefix,key in [('base','base_metrics'),('raw','metrics')]:
            x=df[[f'{prefix}_{v}' for v in DIMS]].to_numpy()
            if not np.isfinite(x).all():
                return False
            mae=float(np.mean(np.abs(x-y).mean(0)*4))
            ccc=float(np.mean([2*((x[:,i]-x[:,i].mean())*(y[:,i]-y[:,i].mean())).mean() /
                               (x[:,i].var()+y[:,i].var()+(x[:,i].mean()-y[:,i].mean())**2+1e-12)
                               for i in range(3)]))
            if abs(mae-rep[key]['mae'])>1e-6 or abs(ccc-rep[key]['ccc'])>1e-6:
                return False
        for name in ('base.pth','readout.pth'):
            ck=torch.load(d/name,map_location='cpu',weights_only=False)
            if (ck.get('budget'),ck.get('seed'),ck.get('fold'),ck.get('init_weight_sha256'),ck.get('u_ids_sha256'))!=(P.budget,P.seed,P.fold,init_sha,P.u_ids_sha256()):
                return False
            if not ck.get('model') or any(not torch.isfinite(v).all() for v in ck['model'].values() if torch.is_tensor(v)):
                return False
        return True
    except Exception:
        return False

def hdtd_student_valid(P):
    """Validate direct histogram distillation including upstream cache and held-out labels."""
    from clean_status import check_run
    d = P.student_dir('hdtd')
    if not fused_valid(P) or check_run(P, 'hdtd'):
        return False
    try:
        rep = json.loads((d / 'result.json').read_text())
        cfg = rep['config']
        expected = {'budget': P.budget, 'arm': 'hdtd', 'seed': P.seed, 'fold': P.fold,
                    'fused': str(P.fused_path()), 'out_dir': str(d),
                    'lam': 0.25, 'steps': 3200, 'batch_size': 16, 'lr': 1e-5,
                    'weight_decay': 5e-4, 'layer_decay': 0.75,
                    'readout_steps': 96, 'readout_lr': 5e-6, 'readout_wd': 0.01,
                    'encoder_init': None, 'device': 'cuda'}
        if rep.get('arm') != 'hdtd' or rep.get('lam') != 0.25:
            return False
        if any(cfg.get(k) != v for k, v in expected.items()):
            return False
        if [x.get('step') for x in rep.get('train_log', [])] != list(range(400, 3201, 400)):
            return False
        _, hold = P.student_unit()
        oof = pd.read_parquet(d / 'oof_predictions.parquet')
        if list(map(str, oof['id'])) != list(map(str, hold['id'])):
            return False
        for dim in DIMS:
            if not np.allclose(oof[f'y_{dim}'], hold[f'{dim}_norm'], atol=1e-6):
                return False
        for name in ('base.pth', 'readout.pth'):
            ck = torch.load(d / name, map_location='cpu', weights_only=False)
            if (ck.get('arm'), ck.get('seed'), ck.get('fold')) != ('hdtd', P.seed, P.fold):
                return False
            if not isinstance(ck.get('model'), dict) or not ck['model']:
                return False
            if any(torch.is_tensor(v) and not torch.isfinite(v).all() for v in ck['model'].values()):
                return False
        return True
    except Exception:
        return False
