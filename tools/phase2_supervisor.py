#!/usr/bin/env python3
"""Manual one-model Phase 2 supervisor; no automatic queue or retry."""
import argparse, ast, fcntl, hashlib, json, os, subprocess, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch

A = Path('/root/autodl-tmp/rankup_project')
REPO = A / 'ssr_clean'  # the validated production worktree and runner
PYTHON = A / 'envs/rankup/bin/python'
NS = A / 'm1_clean_final'
MAINT = A / 'm1_v2_final/MAINTENANCE'
STOP = A / 'm1_v2_final/SUPERVISOR_STOP'
LOCK = A / 'locks/phase2_manual_supervisor.lock'
STATE = NS / 'PHASE2_MANUAL_SUPERVISOR_STATE.json'
RELEASE = NS / 'PHASE2_USER_RELEASE.json'
GATES = NS / 'model_gates'
PREVIOUS = {'ths': 'hu', 'hdtd': 'ths', 'rankup': 'hdtd', 'aan': 'rankup', 'sup6': 'aan', 'uul6': 'sup6', 'hpl': 'uul6', 'rcus': 'hpl'}
ARMS = {'ths': 'ths', 'hdtd': 'hdtd', 'rankup': 'rankup3d', 'aan': 'aan', 'sup6': 'sup6', 'uul6': 'uul6', 'hpl': 'hpl', 'rcus': 'rcus'}
SCRIPTS = {'ths': REPO / 'src/baselines/train_m1_clean.py',
           'hdtd': REPO / 'src/hdtm/train_hdt.py',
           'rankup': REPO / 'scripts/vad_research/train_rankup3d_oof.py',
           'aan': REPO / 'src/baselines/train_aan.py',
           'sup6': REPO / 'src/baselines/train_shallow.py',
           'uul6': REPO / 'src/baselines/train_shallow.py',
           'hpl': REPO / 'src/baselines/train_hpl.py',
           'rcus': REPO / 'src/baselines/train_rcus.py'}
sys.path[:0] = [str(Path(__file__).resolve().parent), str(REPO), str(REPO / 'src/hdtm'), str(REPO / 'tools')]
from budget_protocol import BudgetProtocol
from phase2_guard import fused_valid, hu_archives_valid, point_cache_valid, target_valid, ths_student_valid, rankup_valid, aan_valid, shallow_valid, hpl_valid, rcus_valid

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()

def save(status, model, **extra):
    doc = {'model': model, 'budget': 500, 'status': status,
           'updated': time.strftime('%F %T'), **extra}
    part = STATE.with_suffix('.json.part')
    part.write_text(json.dumps(doc, indent=2) + '\n')
    part.replace(STATE)

def student_basic(P, arm):
    d = P.student_dir(arm)
    try:
        rep = json.loads((d / 'result.json').read_text())
        df = pd.read_parquet(d / 'oof_predictions.parquet')
        _, hold = P.student_unit()
        if (rep.get('arm'), rep.get('seed'), rep.get('fold')) != (arm, P.seed, P.fold):
            return False
        config = rep['config']
        expected = {'budget': 500, 'steps': 3200, 'batch_size': 16, 'lr': 1e-5,
                    'weight_decay': 5e-4, 'layer_decay': 0.75,
                    'readout_steps': 96, 'readout_lr': 5e-6,
                    'readout_wd': 0.01, 'device': 'cuda'}
        if any(config.get(k) != v for k, v in expected.items()):
            return False
        if config.get('out_dir') != str(d):
            return False
        if arm == 'hu' and config.get('targets') != str(NS / 'targets/point' / f'B_s{P.seed}_f{P.fold}.npz'):
            return False
        if arm == 'hdtd' and config.get('fused') != str(P.fused_path()):
            return False
        if list(map(str, df['id'])) != list(map(str, hold['id'])):
            return False
        y = df[[f'y_{v}' for v in 'VAD']].to_numpy()
        x = df[[f'raw_{v}' for v in 'VAD']].to_numpy()
        if not np.isfinite(x).all() or not np.allclose(y, hold[[f'{v}_norm' for v in 'VAD']].to_numpy(), atol=1e-6):
            return False
        if abs(float(np.mean(np.abs(x-y).mean(0)*4))-rep['metrics']['mae']) > 1e-6:
            return False
        ccc = float(np.mean([2*((x[:,i]-x[:,i].mean())*(y[:,i]-y[:,i].mean())).mean() /
                             (x[:,i].var()+y[:,i].var()+(x[:,i].mean()-y[:,i].mean())**2+1e-12)
                             for i in range(3)]))
        if abs(ccc-rep['metrics']['ccc']) > 1e-6:
            return False
        for name in ('base.pth','readout.pth'):
            ck = torch.load(d / name, map_location='cpu', weights_only=False)
            if (ck.get('arm'), ck.get('seed'), ck.get('fold')) != (arm, P.seed, P.fold):
                return False
            if not ck.get('model') or any(not torch.isfinite(v).all() for v in ck['model'].values() if torch.is_tensor(v)):
                return False
        return True
    except Exception:
        return False

def previous_valid(model):
    prev = PREVIOUS[model]
    if prev == 'hu' and not hu_archives_valid(500):
        return False, 'H-U teacher archives invalid'
    for s in range(3):
        for f in range(5):
            P = BudgetProtocol(500, s, f)
            P.validate()
            if prev == 'hu':
                ok = (student_basic(P, 'hu') and target_valid(P, 'point') and
                      all(point_cache_valid(P, j) for j in range(4)))
            elif prev == 'ths':
                ok = ths_student_valid(P)
            elif prev == 'hdtd':
                ok = student_basic(P, 'hdtd') and fused_valid(P)
            elif prev == 'rankup':
                ok = rankup_valid(P)
            elif prev == 'aan':
                ok = aan_valid(P)
            elif prev == 'sup6':
                ok = shallow_valid(P,'sup6')
            elif prev == 'uul6':
                ok = shallow_valid(P,'uul6')
            else:
                ok = hpl_valid(P)
            if not ok:
                return False, f'{prev} s{s}f{f} audit failed'
    return True, 'PASS'

EXPECTED_DEFAULTS = {
    'ths': {'--budget': 500, '--steps': 3200, '--batch-size': 16,
            '--lr': 1e-5, '--weight-decay': 5e-4, '--layer-decay': 0.75,
            '--lambda-u': 0.25, '--readout-steps': 96,
            '--readout-lr': 5e-6, '--readout-wd': 0.01, '--device': 'cuda'},
    'hdtd': {'--budget': 500, '--steps': 3200, '--batch-size': 16,
             '--lr': 1e-5, '--weight-decay': 5e-4, '--layer-decay': 0.75,
             '--lam': 0.25, '--readout-steps': 96,
             '--readout-lr': 5e-6, '--readout-wd': 0.01, '--device': 'cuda'},
    'rcus': {'--steps':3200,'--batch-size':16,'--lr':1e-5,
             '--weight-decay':5e-4,'--layer-decay':0.75,'--w-u':0.1,
             '--w-r':0.1,'--alpha':0.5,'--tau':0.95,
             '--readout-steps':96,'--readout-lr':5e-6,'--readout-wd':0.01,
             '--device':'cuda'},
    'hpl': {'--steps':3200,'--batch-size':16,'--lr':1e-5,'--fc-lr':1e-4,
            '--unc-lr':1e-4,'--weight-decay':5e-4,'--layer-decay':0.75,
            '--w-ulb':1.0,'--lambda2':1.0,'--mask-p':0.15,'--inner-every':5,
            '--readout-steps':96,'--readout-lr':5e-6,'--readout-wd':0.01,
            '--device':'cuda'},
    'sup6': {'--n-layers':6,'--steps':3200,'--batch-size':16,'--lr':1e-5,
             '--weight-decay':5e-4,'--layer-decay':0.75,'--lambda-u':0.25,
             '--readout-steps':96,'--readout-lr':5e-6,'--readout-wd':0.01,
             '--device':'cuda'},
    'uul6': {'--n-layers':6,'--steps':3200,'--batch-size':16,'--lr':1e-5,
             '--weight-decay':5e-4,'--layer-decay':0.75,'--lambda-u':0.25,
             '--readout-steps':96,'--readout-lr':5e-6,'--readout-wd':0.01,
             '--device':'cuda'},
    'aan': {'--steps':3200,'--batch-size':16,'--lr':1e-5,
            '--weight-decay':5e-4,'--layer-decay':0.75,'--aux-weight':0.1,
            '--readout-steps':96,'--readout-lr':5e-6,'--readout-wd':0.01,
            '--device':'cuda'},
    'rankup': {'--budget': 250, '--p1-steps': 3200, '--p1-lr': 1e-5,
               '--p1-batch-size': 16, '--steps': 160, '--batch-size': 16,
               '--ulb-batch-size': 64, '--lr': 5e-6, '--weight-decay': 0.01,
               '--arc-loss-ratio': 0.05, '--arc-ulb-ratio': 1.0,
               '--p-cutoff': 0.95, '--pl-calib': 'local', '--knn-k': 20,
               '--knn-alpha': 0.4, '--knn-tau': 0.1, '--knn-c0': 0.3,
               '--filter': 'gcf', '--gcf-views': 3, '--gcf-tau': 0.05,
               '--eval-knn-alpha': 0.4, '--eval-knn-k': 20,
               '--eval-scale': 1.2, '--ema-decay': 0.99,
               '--unsup-warmup': 0.4, '--ulb-loss-ratio': 1.0,
               '--mask-prob': 0.15, '--dropout': 0.1, '--device': 'cuda'},
}

def script_defaults_valid(model):
    source = SCRIPTS[model].read_text()
    if model == 'rankup':
        runner_source = (REPO / 'tools/run_phase2.py').read_text()
        if ("ap.add_argument('--pretrain-path', type=Path, required=True)" not in source or
                "'--pretrain-path'" not in runner_source or 'roberta-base-uvr-clean' not in runner_source):
            return False
    elif "pretrained/roberta-base-uvr-clean" not in source:
        return False
    if model in ('aan','sup6','uul6','hpl','rcus'):
        runner_source = (REPO / 'tools/run_phase2.py').read_text()
        if "cmd += ['--budget', a.budget]" not in runner_source or 'BudgetProtocol(a.budget, a.seed, a.fold' not in source:
            return False
    if model in ('sup6','uul6') and "cmd += ['--arm', a.model]" not in runner_source:
        return False
    tree = ast.parse(source)
    defaults = {}
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
            continue
        if node.func.attr != 'add_argument' or not node.args:
            continue
        try:
            flag = ast.literal_eval(node.args[0])
            default = next(k.value for k in node.keywords if k.arg == 'default')
            defaults[flag] = ast.literal_eval(default)
        except (ValueError, TypeError, StopIteration):
            continue
    return all(defaults.get(flag) == value for flag, value in EXPECTED_DEFAULTS[model].items())

def preflight_valid(model):
    if MAINT.exists():
        return False, 'MAINTENANCE active'
    if not torch.cuda.is_available():
        return False, 'CUDA unavailable'
    if not script_defaults_valid(model):
        return False, 'training defaults or UVR path changed'
    dataset = A / 'data/emobank_protocol_v2_clean'
    try:
        frozen = json.loads((dataset / 'HASHES.json').read_text())
        for rel, record in frozen.items():
            p = dataset / rel
            if p.stat().st_size != record['bytes'] or sha(p) != record['sha256']:
                return False, f'frozen data changed: {rel}'
        uvr = A / 'pretrained/roberta-base-uvr-clean'
        init = json.loads((uvr / 'INIT_MANIFEST.json').read_text())
        if (sha(uvr / 'model.safetensors') != init['weight_sha256'] or init['corpus_n'] != 6000 or
                init['optimizer_updates'] != 94 or
                init['corpus_ids_sha256'] != BudgetProtocol(500,0,0).u_ids_sha256() or
                not all(init[k] for k in ('no_labels','no_dev','no_test'))):
            return False, 'UVR origin/weight mismatch'
        for s in range(3):
            for f in range(5):
                P = BudgetProtocol(500, s, f)
                P.validate()
                if model not in ('rankup','aan','sup6','uul6','hpl','rcus') and not fused_valid(P):
                    return False, f'fused s{s}f{f} invalid'
                if model == 'uul6' and not target_valid(P,'point'):
                    return False, f'point target s{s}f{f} invalid'
                out = P.student_dir(ARMS[model])
                if out.exists() and any(out.iterdir()):
                    valid = ths_student_valid(P) if model == 'ths' else rankup_valid(P) if model == 'rankup' else aan_valid(P) if model == 'aan' else shallow_valid(P,model) if model in ('sup6','uul6') else hpl_valid(P) if model == 'hpl' else rcus_valid(P) if model == 'rcus' else student_basic(P, 'hdtd')
                    if not valid:
                        return False, f'incomplete existing {model} s{s}f{f}'
        return True, 'PASS'
    except Exception as exc:
        return False, f'preflight error: {exc}'

def release_valid(model):
    prev = PREVIOUS[model]
    try:
        audit_path = GATES / f'{prev}_500_AUDIT.json'
        pre_path = GATES / f'{model}_500_PREFLIGHT.json'
        release = json.loads(RELEASE.read_text())
        audit = json.loads(audit_path.read_text())
        pre = json.loads(pre_path.read_text())
        head = subprocess.check_output(['git','rev-parse','HEAD'], cwd=REPO, text=True).strip()
        if (release.get('approved') is not True or release.get('model') != model or
            release.get('previous_model') != prev or release.get('budget') != 500):
            return False, 'release identity mismatch'
        if (release.get('previous_audit_sha256') != sha(audit_path) or
            release.get('next_preflight_sha256') != sha(pre_path)):
            return False, 'gate record hash mismatch'
        if (audit.get('PASS') is not True or audit.get('model') != prev or
            audit.get('budget') != 500 or audit.get('n_units') != 15):
            return False, 'previous audit not PASS'
        if (pre.get('PASS') is not True or pre.get('model') != model or
            pre.get('budget') != 500 or pre.get('git_commit') != head):
            return False, 'preflight not PASS or code changed'
        if pre.get('train_script_sha256') != sha(SCRIPTS[model]) or pre.get('runner_sha256') != sha(REPO / 'tools/run_phase2.py'):
            return False, 'training code changed after preflight'
        dataset_hash = sha(A / 'data/emobank_protocol_v2_clean/HASHES.json')
        uvr_hash = sha(A / 'pretrained/roberta-base-uvr-clean/model.safetensors')
        if pre.get('dataset_manifest_sha256') != dataset_hash or pre.get('uvr_weight_sha256') != uvr_hash:
            return False, 'data or UVR changed after preflight'
        return True, 'PASS'
    except Exception as exc:
        return False, f'release missing/invalid: {exc}'

def active_runner():
    for proc in Path('/proc').iterdir():
        if not proc.name.isdigit():
            continue
        try:
            cmd = (proc / 'cmdline').read_bytes().replace(b'\0', b' ').decode(errors='replace')
        except Exception:
            continue
        direct = any(name in cmd for name in ('train_m1_clean.py','train_hdt.py','train_hist.py',
                                               'train_point_teacher.py','train_shallow.py',
                                               'train_aan.py','train_hpl.py','train_rcus.py',
                                               'train_rankup3d_oof.py'))
        runner = any(name in cmd and '--execute' in cmd for name in ('run_phase2.py','run_modelwise.py'))
        if direct or runner:
            return int(proc.name), cmd.strip()
    return None, None

def inspect(model):
    pid, cmd = active_runner()
    prev, prev_reason = previous_valid(model)
    pre, pre_reason = preflight_valid(model)
    release, release_reason = release_valid(model)
    return {'model': model, 'budget': 500, 'previous_audit': prev,
            'previous_reason': prev_reason, 'next_preflight': pre,
            'preflight_reason': pre_reason, 'release': release,
            'release_reason': release_reason, 'active_runner_pid': pid,
            'active_runner_cmd': cmd, 'stop_marker': STOP.exists(),
            'maintenance': MAINT.exists()}

def write_audit(model):
    GATES.mkdir(parents=True, exist_ok=True)
    path = GATES / f'{model}_500_AUDIT.json'
    if path.exists():
        raise FileExistsError(f'preserving existing audit: {path}')
    units = []
    for seed in range(3):
        for fold in range(5):
            P = BudgetProtocol(500, seed, fold)
            d = P.student_dir(ARMS[model])
            rep = json.loads((d / 'result.json').read_text())
            names = ('p1.pth','final.pth') if model == 'rankup' else ('base.pth','readout.pth')
            units.append({'seed': seed, 'fold': fold, 'metrics': rep['metrics'],
                          'result_sha256': sha(d / 'result.json'),
                          'oof_sha256': sha(d / 'oof_predictions.parquet'),
                          'weights': {name: sha(d / name) for name in names}})
    checks = (['15 clean split IDs, OOF gold and MAE/CCC',
               '15 P1 and final checkpoint identities and finite tensors',
               'UVR-clean origin and unlabeled pool hash'] if model == 'rankup' else
              ['15 clean split IDs, OOF gold and MAE/CCC',
               '15 base and readout checkpoint identities and finite tensors',
               'UVR-clean origin and frozen labels'] if model == 'aan' else
              ['15 clean split IDs, OOF gold and MAE/CCC',
               '15 six-layer base and readout weights with UVR source',
               'point-teacher targets validated when UUL-6'] if model in ('sup6','uul6') else
              ['15 clean split IDs, OOF gold and MAE/CCC',
               '15 base uncertainty and readout weights with UVR source',
               '6000 public unlabeled IDs and strong masking recorded'] if model == 'hpl' else
              ['15 clean split IDs, OOF gold and MAE/CCC',
               '15 ranking base and readout weights with UVR source',
               '6000 public unlabeled IDs and ranking loss recorded'] if model == 'rcus' else
              ['15 clean split IDs, OOF gold and MAE/CCC',
               '15 base and readout checkpoint identities and finite tensors',
               'validated teacher target/cache source'])
    doc = {'model': model, 'budget': 500, 'PASS': True, 'n_units': 15,
           'git_commit': subprocess.check_output(['git','rev-parse','HEAD'],
                                                 cwd=REPO, text=True).strip(),
           'checks': checks,
           'units': units}
    part = path.with_suffix('.json.part')
    part.write_text(json.dumps(doc, indent=2) + '\n')
    part.replace(path)
    return sha(path)

def execute(model):
    LOCK.parent.mkdir(parents=True, exist_ok=True)
    with LOCK.open('w') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit('another manual supervisor is active')
        pid, cmd = active_runner()
        if pid is not None:
            save('BLOCKED_RUNNING', model, active_runner_pid=pid, active_runner_cmd=cmd)
            raise SystemExit('another Phase 2 runner is active')
        release_hash = sha(RELEASE) if RELEASE.is_file() else None
        if STATE.is_file():
            old = json.loads(STATE.read_text())
            if release_hash is not None and old.get('release_sha256') == release_hash:
                raise SystemExit('release already consumed; new user approval required')
        facts = inspect(model)
        if not (facts['previous_audit'] and facts['next_preflight'] and facts['release']):
            save('BLOCKED_GATE', model, checks=facts)
            raise SystemExit('audit/preflight/release gate failed')
        log = NS / 'logs' / f'{model}_500_manual_supervisor.log'
        with log.open('a') as out:
            proc = subprocess.Popen([str(PYTHON), str(REPO / 'tools/run_phase2.py'),
                                     '--model', model, '--budget', '500', '--execute'],
                                    cwd=REPO, stdout=out, stderr=subprocess.STDOUT,
                                    env=dict(os.environ, SSR_ASSETS=str(A)))
            save('RUNNING', model, runner_pid=proc.pid, release_sha256=release_hash,
                 code_commit=subprocess.check_output(['git','rev-parse','HEAD'],
                                                      cwd=REPO, text=True).strip())
            rc = proc.wait()
        if rc:
            save('FAILED_WAIT_USER', model, runner_pid=proc.pid,
                 release_sha256=release_hash, return_code=rc)
            return rc
        for s in range(3):
            for f in range(5):
                P = BudgetProtocol(500,s,f)
                ok = ths_student_valid(P) if model == 'ths' else rankup_valid(P) if model == 'rankup' else aan_valid(P) if model == 'aan' else shallow_valid(P,model) if model in ('sup6','uul6') else hpl_valid(P) if model == 'hpl' else rcus_valid(P) if model == 'rcus' else student_basic(P, 'hdtd') and fused_valid(P)
                if not ok:
                    save('AUDIT_FAILED_WAIT_USER', model, runner_pid=proc.pid,
                         release_sha256=release_hash, failed_unit=f's{s}f{f}')
                    return 2
        try:
            audit_hash = write_audit(model)
        except Exception as exc:
            save('AUDIT_REPORT_FAILED_WAIT_USER', model, runner_pid=proc.pid,
                 release_sha256=release_hash, error=str(exc))
            return 3
        next_model = {'ths': 'hdtd', 'hdtd': 'rankup', 'rankup': 'aan', 'aan':'sup6', 'sup6':'uul6', 'uul6':'hpl', 'hpl':'rcus'}.get(model)
        next_check = preflight_valid(next_model) if next_model else (False, 'validator not implemented')
        save('COMPLETE_WAIT_USER', model, runner_pid=proc.pid,
             release_sha256=release_hash, n_units=15,
             audit_sha256=audit_hash, next_model=next_model,
             next_preflight={'PASS': next_check[0], 'reason': next_check[1]})
        return 0

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', choices=tuple(PREVIOUS), required=True)
    ap.add_argument('--budget', type=int, choices=(500,), default=500)
    ap.add_argument('--execute', action='store_true')
    args = ap.parse_args()
    if args.execute:
        return execute(args.model)
    print(json.dumps(inspect(args.model), indent=2))
    return 0

if __name__ == '__main__':
    raise SystemExit(main())
