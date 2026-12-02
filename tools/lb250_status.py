#!/usr/bin/env python3
"""Strict completeness checks for LB250 formal units (teacher / fused / P-CE / run).

Exit code 0 only when every requested artifact exists *and* is fully valid for
the frozen protocol.  Used by the formal queue for resume decisions, so a stale
or partial file can never be treated as "done".
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
A = Path('/root/autodl-tmp/rankup_project')
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / 'src/hdtm'))
from budget_protocol import BudgetProtocol  # noqa: E402
from initialization import resolve_init  # noqa: E402
from artifact_meta import validate_meta, parse_meta, config_sha  # noqa: E402

DIMS = ('V', 'A', 'D')
ARMS = ('hs', 'hdtm', 'pce', 'rankup3d', 'hdtd', 'hu')


def sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, 'rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def _ccc(y, p):
    return float(2 * ((y - y.mean()) * (p - p.mean())).mean()
                 / (y.var() + p.var() + (y.mean() - p.mean()) ** 2 + 1e-12))


def _v2_meta(z, P, require, name):
    if 'meta' not in z.files:
        return [f'{name}: missing provenance meta']
    return _v2_meta_dict(json.loads(str(z['meta'])), P, require, name)


def _v2_meta_dict(meta, P, require, name):
    try:
        validate_meta(meta, P, require, name=name)
        return []
    except SystemExit as e:
        return [str(e)]


def _formal_config(cfg, P, *, teacher=None, arm=None, pretrain=False):
    """Check settings that define the matched formal experiment."""
    if not isinstance(cfg, dict):
        return ['missing training config']
    expected = {'protocol': 'v2', 'budget': P.budget, 'seed': P.seed, 'fold': P.fold,
                'init': P.init_kind, 'batch_size': 16, 'lr': 1e-5,
                'weight_decay': 5e-4, 'layer_decay': 0.75, 'device': 'cuda'}
    if arm == 'rankup3d':
        expected = {'protocol': 'v2', 'budget': P.budget, 'seed': P.seed, 'fold': P.fold,
                    'init': P.init_kind, 'device': 'cuda', 'batch_size': 16,
                    'p1_batch_size': 16, 'p1_steps': 3200, 'p1_lr': 1e-5,
                    'steps': 160, 'lr': 5e-6, 'weight_decay': 0.01}
    if arm == 'rankup3d':
        pass
    elif teacher is not None:
        expected.update(j=teacher, target=P.target, steps=3200, readout_steps=96,
                        readout_lr=5e-6, readout_wd=0.01)
    elif pretrain:
        expected.update(mode='pce', epochs=1, lambda_r=1.0)
    else:
        expected.update(arm='hdtm' if arm == 'pce' else arm, steps=3200,
                        readout_steps=96, readout_lr=5e-6, readout_wd=0.01)
        if arm in ('hs', 'hu'):
            expected['lambda_u'] = 0.25
        if arm == 'hu':
            expected['targets'] = str(P.hu_target_path)
        if arm in ('hdtm', 'pce', 'hdtd'):
            expected['lam'] = 0.25
            expected['fused'] = str(P.fused_path())
            expected['encoder_init'] = str(P.pretrain_path('pce')) if arm == 'pce' else None
    return [f'config {key}={cfg.get(key)!r} != {value!r}'
            for key, value in expected.items() if cfg.get(key) != value]


def _weight_issues(path: Path, field: str) -> list[str]:
    import torch
    if not path.is_file():
        return [f'missing {path}']
    try:
        ck = torch.load(path, map_location='cpu', weights_only=False)
        state = ck.get(field)
        if not isinstance(state, dict) or not state:
            return [f'{path}: missing {field} state']
        if not all(isinstance(v, torch.Tensor) and torch.isfinite(v).all().item()
                   for v in state.values()):
            return [f'{path}: nonfinite or non-tensor weights']
        return []
    except Exception as exc:
        return [f'{path}: unreadable checkpoint: {exc}']


def check_teacher(P: BudgetProtocol, j: int) -> list[str]:
    issues: list[str] = []
    path = P.teacher_path(j)
    if not path.is_file():
        return [f'missing {path}']
    try:
        z = np.load(path, allow_pickle=True)
        need = {'hold_ids', 'hold_y', 'hold_pred', 'u_ids', 'u_pred', 'u_probs', 'train_ids'}
        missing = need - set(z.files)
        if missing:
            return [f'missing keys {sorted(missing)}']
        tr, ho, _ = P.teacher_unit(j)
        if list(z['train_ids']) != list(tr['id']):
            issues.append('train_ids differ from protocol')
        if list(z['hold_ids']) != list(ho['id']):
            issues.append('hold_ids differ from protocol')
        u_ids = P.load_u_ids()
        if list(z['u_ids']) != u_ids:
            issues.append('u_ids order differs from protocol')
        if 'budget' in z.files and int(z['budget']) != P.budget:
            issues.append(f"budget {int(z['budget'])} != {P.budget}")
        if 'u_ids_sha256' in z.files and str(z['u_ids_sha256']) != P.u_ids_sha256():
            issues.append('u_ids_sha256 differs')
        if P.protocol == 'v2':
            init = resolve_init(P.init_kind, P.protocol)
            issues += _v2_meta(z, P, {'teacher': j, 'target': P.target, 'init_kind': P.init_kind,
                                      'init_sha256': init.weight_sha256}, f'teacher{j}')
            meta = parse_meta(str(z['meta']), f'teacher{j}')
            cfg = meta.get('train_config')
            issues += _formal_config(cfg, P, teacher=j)
            if cfg and meta.get('config_sha256') != config_sha(cfg):
                issues.append('teacher config hash mismatch')
        y, hp, up, pr = z['hold_y'], z['hold_pred'], z['u_pred'], z['u_probs']
        if y.shape != (len(ho), 3) or hp.shape != (len(ho), 3):
            issues.append(f'hold shapes {y.shape} {hp.shape}')
        if up.shape != (len(u_ids), 3) or pr.shape != (len(u_ids), 3, 20):
            issues.append(f'unlabeled shapes {up.shape} {pr.shape}')
        for name, arr in (('hold_y', y), ('hold_pred', hp), ('u_pred', up), ('u_probs', pr)):
            if not np.isfinite(arr).all():
                issues.append(f'nonfinite {name}')
        if pr.shape == (len(u_ids), 3, 20) and ((pr < 0).any() or not np.allclose(pr.sum(-1), 1, atol=1e-3)):
            issues.append('u_probs not normalised')
    except Exception as exc:  # corrupt npz / bad pickle
        issues.append(f'read error: {exc}')
    return issues


def check_fused(P: BudgetProtocol) -> list[str]:
    issues: list[str] = []
    for j in range(4):
        issues += [f'teacher{j}: {x}' for x in check_teacher(P, j)]
    path = P.fused_path()
    if not path.is_file():
        return issues + [f'missing {path}']
    if issues:
        return issues + ['teachers incomplete; fused not trusted']
    try:
        z = np.load(path, allow_pickle=True)
        u_ids = P.load_u_ids()
        if list(z['u_ids']) != u_ids:
            issues.append('fused u_ids order differs')
        pr, val = z['u_probs'], z['u_value']
        if pr.shape != (len(u_ids), 3, 20) or val.shape != (len(u_ids), 3):
            issues.append(f'fused shapes {pr.shape} {val.shape}')
        if not (np.isfinite(pr).all() and np.isfinite(val).all()):
            issues.append('fused nonfinite')
        if pr.shape == (len(u_ids), 3, 20) and not np.allclose(pr.sum(-1), 1, atol=1e-3):
            issues.append('fused probs not normalised')
        mean = np.mean([np.load(P.teacher_path(j), allow_pickle=True)['u_probs'] for j in range(4)], axis=0)
        if pr.shape == mean.shape and not np.allclose(pr, mean, atol=1e-5):
            issues.append('fused probs differ from teacher mean')
        teacher_value_mean = np.mean([np.load(P.teacher_path(j), allow_pickle=True)['u_pred']
                                      for j in range(4)], axis=0)
        stored_mean = z['u_value_mean']
        if (stored_mean.shape != (len(u_ids), 3) or not np.isfinite(stored_mean).all()
                or not np.allclose(stored_mean, teacher_value_mean, atol=1e-6)):
            issues.append('fused u_value_mean differs from four teacher predictions')
        if 'u_ids_sha256' in z.files and str(z['u_ids_sha256']) != P.u_ids_sha256():
            issues.append('fused u_ids_sha256 differs')
        if P.protocol == 'v2':
            init = resolve_init(P.init_kind, P.protocol)
            issues += _v2_meta(z, P, {'init_kind': P.init_kind, 'target': P.target,
                                      'init_sha256': init.weight_sha256,
                                      'teacher_sha256': [sha_file(P.teacher_path(j)) for j in range(4)]}, 'fused')
            import torch
            from hist_loss import decode_corrected
            q = torch.tensor(pr, dtype=torch.float32)
            v = decode_corrected(torch.log(q.clamp_min(1e-12))).numpy()
            if not np.allclose(v, val, atol=1e-6):
                issues.append('fused u_value not reproducible from fused probabilities')
    except Exception as exc:
        issues.append(f'fused read error: {exc}')
    return issues


def check_pce(P: BudgetProtocol) -> list[str]:
    issues: list[str] = []
    path = P.pretrain_path('pce')
    if not path.is_file():
        return [f'missing {path}']
    try:
        import torch
        ck = torch.load(path, map_location='cpu', weights_only=False)
        if int(ck.get('budget', -1)) != P.budget:
            issues.append(f"pce budget {ck.get('budget')} != {P.budget}")
        if int(ck.get('total_steps', -1)) != P.pce_steps():
            issues.append(f"pce steps {ck.get('total_steps')} != {P.pce_steps()}")
        if ck.get('sha_fused') != sha_file(P.fused_path()):
            issues.append('pce sha_fused differs from current fused cache')
        if ck.get('sha_uids') != sha_file(P.u_ids_path):
            issues.append('pce sha_uids differs')
        if not ck.get('finite_encoder', False):
            issues.append('pce encoder nonfinite')
        if not isinstance(ck.get('encoder'), dict) or not ck['encoder'] or not all(
                isinstance(v, torch.Tensor) and torch.isfinite(v).all().item()
                for v in ck['encoder'].values()):
            issues.append('pce actual encoder weights invalid')
        if P.protocol == 'v2':
            init = resolve_init(P.init_kind, P.protocol)
            issues += _v2_meta_dict(ck.get('meta', {}), P,
                                    {'total_steps': P.pce_steps(), 'fused_sha256': sha_file(P.fused_path()),
                                     'init_kind': P.init_kind, 'target': P.target,
                                     'init_sha256': init.weight_sha256}, 'pce')
            issues += _formal_config(ck.get('config'), P, pretrain=True)
            if ck.get('meta') and parse_meta(ck['meta'], 'pce').get('config_sha256') != config_sha(ck.get('config', {})):
                issues.append('pce config hash mismatch')
    except Exception as exc:
        issues.append(f'pce read error: {exc}')
    return issues


def check_hu_target(P: BudgetProtocol, path: Path | None = None) -> list[str]:
    issues = []
    path = Path(path or Path(P.hu_target_path))
    if not path.is_file():
        return [f'missing H-U target {path}']
    try:
        z = np.load(path, allow_pickle=True)
        need = {'u_ids', 'target_raw', 'fused_sha256', 'teacher_sha256', 'init_sha256', 'meta'}
        missing = need - set(z.files)
        if missing:
            return [f'H-U target missing keys {sorted(missing)}']
        if list(z['u_ids']) != P.load_u_ids():
            issues.append('H-U target u_ids order differs from protocol')
        t = np.asarray(z['target_raw'], dtype=np.float32)
        if t.shape != (len(P.load_u_ids()), 3) or not np.isfinite(t).all():
            issues.append(f'H-U target shape/value invalid: {t.shape}')
        elif t.min() < 0 or t.max() > 1:
            issues.append('H-U target outside normalized [0,1]')
        fused = P.fused_path()
        fz = np.load(fused, allow_pickle=True)
        fmeta = parse_meta(str(fz['meta']), 'fused')
        expected_target = np.asarray(fz['u_value_mean'], dtype=np.float32)
        if t.shape != expected_target.shape or not np.array_equal(t, expected_target):
            issues.append('H-U target values differ from fused four-teacher mean')
        init = resolve_init(P.init_kind, P.protocol)
        validate_meta(parse_meta(str(z['meta']), 'hu_target'), P,
                      {'kind': 'hu', 'fused_sha256': sha_file(fused),
                       'teacher_sha256': fmeta.get('teacher_sha256'),
                       'init_kind': P.init_kind, 'init_sha256': init.weight_sha256},
                      name='hu_target')
        if str(z['init_sha256']) != init.weight_sha256:
            issues.append('H-U target init sha mismatch')
        if str(z['fused_sha256']) != sha_file(fused):
            issues.append('H-U target fused sha mismatch')
    except SystemExit as exc:
        issues.append(str(exc))
    except Exception as exc:
        issues.append(f'H-U target read error: {exc}')
    return issues


def check_run(P: BudgetProtocol, arm: str, run_dir: str | Path | None = None) -> list[str]:
    issues: list[str] = []
    d = Path(run_dir) if run_dir is not None else P.student_dir(arm)
    rj, oof = d / 'result.json', d / 'oof_predictions.parquet'
    if not rj.is_file():
        return [f'missing {rj}']
    if not oof.is_file():
        return [f'missing {oof}']
    try:
        rep = json.loads(rj.read_text())
        cfg = rep.get('config', {})
        if int(cfg.get('budget', -1)) != P.budget:
            issues.append(f"config budget {cfg.get('budget')} != {P.budget}")
        if int(cfg.get('seed', -1)) != P.seed or int(cfg.get('fold', -1)) != P.fold:
            issues.append('config seed/fold mismatch')
        if P.protocol == 'v2':
            init = resolve_init(P.init_kind, P.protocol)
            req = {'init_kind': P.init_kind, 'target': P.target, 'init_sha256': init.weight_sha256}
            if arm in ('hdtm', 'pce', 'hdtd'):
                req['fused_sha256'] = sha_file(P.fused_path())
            issues += _v2_meta_dict(rep.get('meta', {}), P, req, f'run-{arm}')
            issues += _formal_config(cfg, P, arm=arm)
            if rep.get('meta') and parse_meta(rep['meta'], f'run-{arm}').get('config_sha256') != config_sha(cfg):
                issues.append('run config hash mismatch')
        if arm in ('hs', 'hdtm', 'pce', 'hdtd'):
            if int(rep.get('seed', -1)) != P.seed or int(rep.get('fold', -1)) != P.fold:
                issues.append('result seed/fold mismatch')
            if not (d / 'readout.pth').is_file() or (d / 'readout.pth').stat().st_size < 1_000_000:
                issues.append('missing/short readout.pth')
            if P.protocol == 'v2':
                issues += _weight_issues(d / 'base.pth', 'model')
                issues += _weight_issues(d / 'readout.pth', 'model')
            if arm == 'hs' and rep.get('arm') != 'hs':
                issues.append('arm != hs')
            if arm in ('hdtm', 'pce') and rep.get('arm') != 'hdtm':
                issues.append('arm != hdtm')
            if arm == 'hdtd' and rep.get('arm') != 'hdtd':
                issues.append('arm != hdtd')
            if arm in ('hdtm', 'hdtd'):
                fp = Path(str(cfg.get('fused', '')))
                if run_dir is None and fp != P.fused_path():
                    issues.append('fused path mismatch')
                if not fp.is_file():
                    issues.append(f'missing fused {fp}')
                else:
                    try:
                        z = np.load(fp, allow_pickle=True)
                        if list(z['u_ids']) != P.load_u_ids():
                            issues.append('fused u_ids order differs')
                        if z['u_probs'].shape != (len(P.load_u_ids()), 3, 20):
                            issues.append('fused prob shape differs')
                    except Exception as exc:
                        issues.append(f'fused read error: {exc}')
            if arm == 'pce':
                enc = Path(str(cfg.get('encoder_init', '')))
                if enc != P.pretrain_path('pce'):
                    issues.append('encoder_init path mismatch')
                issues += [f'pce: {x}' for x in check_pce(P)]
                if P.protocol == 'v2' and rep.get('meta', {}).get('encoder_init_sha256') != sha_file(enc):
                    issues.append('pce encoder_init sha mismatch')
        elif arm == 'hu':
            if rep.get('arm') != 'hu':
                issues.append('arm != hu')
            if P.protocol == 'v2':
                issues += _weight_issues(d / 'base.pth', 'model')
                issues += _weight_issues(d / 'readout.pth', 'model')
            if Path(str(cfg.get('targets', ''))) != P.hu_target_path:
                issues.append('H-U target path mismatch')
            issues += [f'fused: {x}' for x in check_fused(P)]
            issues += check_hu_target(P, Path(str(cfg.get('targets', ''))) if cfg.get('targets') else None)
        elif arm == 'rankup3d':
            if rep.get('model') != 'RankUp-3D' and rep.get('arm') != 'rankup3d':
                issues.append('not a RankUp-3D result')
            exp_hold = len(P.outer_hold_ids())
            exp_train = P.budget - exp_hold
            if int(rep.get('n_train', -1)) != exp_train or int(rep.get('n_hold', -1)) != exp_hold:
                issues.append(f'rankup train/hold count mismatch ({exp_train}/{exp_hold})')
            if int(rep.get('n_unlabeled', -1)) != len(P.load_u_ids()):
                issues.append('rankup unlabeled count mismatch')
            ckpt = (run_dir / 'checkpoint.pth') if run_dir else Path(str(cfg.get('out', ''))) / 'checkpoint.pth'
            if not ckpt.is_file():
                issues.append(f'missing checkpoint {ckpt}')
            else:
                try:
                    import torch
                    import io
                    ck = torch.load(io.BytesIO(ckpt.read_bytes()), map_location='cpu', weights_only=False)
                    if 'model' not in ck or 'meta' not in ck:
                        issues.append('checkpoint missing model/meta')
                    else:
                        init = resolve_init(P.init_kind, P.protocol)
                        validate_meta(parse_meta(ck['meta'], 'rankup_checkpoint'), P,
                                      {'model': 'RankUp-3D', 'init_kind': P.init_kind,
                                       'init_sha256': init.weight_sha256}, name='rankup_checkpoint')
                        if int(ck.get('budget', -1)) != P.budget or int(ck.get('seed', -1)) != P.seed \
                                or int(ck.get('fold', -1)) != P.fold:
                            issues.append('checkpoint budget/seed/fold mismatch')
                        if ck.get('init_sha256') != init.weight_sha256:
                            issues.append('checkpoint init sha mismatch')
                except SystemExit as exc:
                    issues.append(str(exc))
                except Exception as exc:
                    issues.append(f'checkpoint read error: {exc}')
        else:
            issues.append(f'unknown arm {arm}')
        if not isinstance(rep.get('metrics'), dict) or 'mae' not in rep['metrics']:
            issues.append('missing metrics')
        df = pd.read_parquet(oof)
        cols = ['id'] + [f'{p}_{x}' for p in ('y', 'raw') for x in DIMS]
        if any(c not in df for c in cols):
            issues.append('oof missing columns')
        else:
            hold = set(P.outer_hold_ids())
            if len(df) != len(hold) or set(df['id']) != hold or not df['id'].is_unique:
                issues.append(f'oof ids/rows invalid: {len(df)}')
            Y = df[[f'y_{x}' for x in DIMS]].to_numpy(float)
            Pm = df[[f'raw_{x}' for x in DIMS]].to_numpy(float)
            if not (np.isfinite(Y).all() and np.isfinite(Pm).all()):
                issues.append('nonfinite oof')
            elif 'metrics' in rep and 'mae' in rep['metrics']:
                mae = float(np.mean([np.abs(Pm[:, i] - Y[:, i]).mean() * 4 for i in range(3)]))
                ccc = float(np.mean([_ccc(Y[:, i], Pm[:, i]) for i in range(3)]))
                if abs(mae - float(rep['metrics']['mae'])) > 1e-5:
                    issues.append(f"oof MAE {mae:.6f} != stored {rep['metrics']['mae']:.6f}")
                if 'ccc' in rep['metrics'] and abs(ccc - float(rep['metrics']['ccc'])) > 1e-4:
                    issues.append(f"oof CCC {ccc:.6f} != stored {rep['metrics']['ccc']:.6f}")
    except Exception as exc:
        issues.append(f'run read error: {exc}')
    return issues


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=('teacher', 'fused', 'hu_target', 'pce', 'run'))
    ap.add_argument('--budget', type=int, default=250, choices=(250, 500, 1000))
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--fold', type=int, required=True)
    ap.add_argument('--j', type=int, default=0)
    ap.add_argument('--arm', choices=ARMS)
    ap.add_argument('--run-dir', type=Path, default=None,
                    help='explicit run directory (for ablations outside the standard namespace)')
    ap.add_argument('--protocol', choices=('v1', 'v2'), default='v1')
    ap.add_argument('--init', choices=('raw', 'uvr_v2', 'uvr_legacy'), default='raw')
    ap.add_argument('--target', choices=('gauss', 'hard', 'linear', 'ggl'), default='gauss')
    ap.add_argument('--quiet', action='store_true')
    a = ap.parse_args()
    P = BudgetProtocol(a.budget, a.seed, a.fold, protocol=a.protocol, init=a.init, target=a.target)
    if a.stage == 'teacher':
        issues = check_teacher(P, a.j)
    elif a.stage == 'fused':
        issues = check_fused(P)
    elif a.stage == 'hu_target':
        issues = check_hu_target(P)
    elif a.stage == 'pce':
        issues = check_pce(P)
    else:
        if not a.arm:
            ap.error('--arm required for run stage')
        issues = check_run(P, a.arm, a.run_dir)
    if issues:
        if not a.quiet:
            print('INVALID ' + '; '.join(issues))
        return 1
    if not a.quiet:
        print('OK')
    return 0


if __name__ == '__main__':
    sys.exit(main())
