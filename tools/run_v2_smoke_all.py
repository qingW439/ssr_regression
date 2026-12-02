#!/usr/bin/env python3
"""Short GPU smoke across 250/500/1000 x raw/uvr, including H-U (TEST_ONLY)."""
import fcntl
import json
import os
import subprocess
import sys
import time
from pathlib import Path

A = Path('/root/autodl-tmp/rankup_project')
R = A / 'ssr_regression'
PY = A / 'envs/rankup/bin/python'
sys.path.insert(0, str(R))
sys.path.insert(0, str(R / 'src/hdtm'))
sys.path.insert(0, str(R / 'tools'))
from budget_protocol import BudgetProtocol  # noqa: E402
import v2_stage_recovery as recovery  # noqa: E402


def run(cmd, log):
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, 'a') as f:
        f.write(f"\n[{time.strftime('%F %T')}] {' '.join(map(str, cmd))}\n")
        f.flush()
        return subprocess.run([str(x) for x in cmd], stdout=f, stderr=subprocess.STDOUT).returncode


def main():
    os.environ['SSR_ASSETS'] = str(A)
    os.environ['SSR_V2_NAMESPACE'] = str(A / 'm1_v2_final/_smoke_all')
    os.environ['OMP_NUM_THREADS'] = '1'
    os.environ['OPENBLAS_NUM_THREADS'] = '1'
    os.environ['MKL_NUM_THREADS'] = '1'
    os.environ['MALLOC_ARENA_MAX'] = '1'
    lock = open(A / 'locks/gpu0.lock', 'w')
    fcntl.flock(lock, fcntl.LOCK_EX)
    recovery.QUARANTINE = A / 'm1_v2_final/_smoke_all/quarantine'
    ok = []
    for b in (250, 500, 1000):
        for init in ('raw', 'uvr_v2'):
            tag = f'lb{b}_{init}'
            log = A / 'm1_v2_final/_smoke_all' / f'{tag}.log'
            P = BudgetProtocol(b, 0, 1, protocol='v2', init=init, target='gauss')
            unit_dir = P.unit_dir(init, 'gauss')
            if unit_dir.exists():
                recovery.quarantine(unit_dir, tag, 'smoke_unit', 'refresh smoke at current code')
            print('SMOKE', tag, flush=True)
            for j in range(4):
                rc = run([PY, R / 'src/hdtm/train_teacher_hist.py', '--protocol', 'v2', '--budget', b,
                          '--seed', 0, '--fold', 1, '--j', j, '--init', init, '--target', 'gauss',
                          '--steps', 20, '--readout-steps', 2, '--out', P.teacher_path(j)], log)
                if rc: raise SystemExit(f'teacher failed {tag} {j}')
            rc = run([PY, R / 'src/hdtm/make_fused_fold.py', '--protocol', 'v2', '--budget', b,
                      '--seed', 0, '--fold', 1, '--init', init, '--target', 'gauss'], log)
            if rc: raise SystemExit(f'fused failed {tag}')
            rc = run([PY, R / 'tools/make_hu_targets.py', '--protocol', 'v2', '--budget', b,
                      '--seed', 0, '--fold', 1, '--init', init], log)
            if rc: raise SystemExit(f'H-U target failed {tag}')
            for arm in ('hs', 'hu', 'hdtm', 'hdtd'):
                out = P.student_dir(arm)
                script = R / ('src/baselines/train_hist.py' if arm in ('hs', 'hu') else 'src/hdtm/train_hdt.py')
                cmd = [PY, script, '--protocol', 'v2', '--budget', b, '--seed', 0, '--fold', 1,
                       '--arm', arm, '--init', init, '--steps', 10, '--readout-steps', 2, '--out-dir', out]
                if arm in ('hdtm', 'hdtd'): cmd += ['--fused', P.fused_path()]
                if arm == 'hu': cmd += ['--targets', P.hu_target_path]
                rc = run(cmd, log)
                if rc: raise SystemExit(f'{arm} failed {tag}')
            ck = P.pretrain_path('pce')
            rc = run([PY, R / 'src/hdtm/pretrain_vad_repr.py', '--protocol', 'v2', '--budget', b,
                      '--seed', 0, '--fold', 1, '--mode', 'pce', '--init', init, '--out', ck], log)
            if rc: raise SystemExit(f'pce pretrain failed {tag}')
            rc = run([PY, R / 'src/hdtm/train_hdt.py', '--protocol', 'v2', '--budget', b,
                      '--seed', 0, '--fold', 1, '--arm', 'hdtm', '--init', init,
                      '--fused', P.fused_path(), '--encoder-init', ck,
                      '--steps', 10, '--readout-steps', 2, '--out-dir', P.student_dir('pce')], log)
            if rc: raise SystemExit(f'pce student failed {tag}')
            rc = run([PY, R / 'scripts/vad_research/train_rankup3d_oof.py', '--protocol', 'v2',
                      '--budget', b, '--seed', 0, '--fold', 1, '--init', init,
                      '--p1-steps', 5, '--steps', 2, '--out', P.student_dir('rankup3d')], log)
            if rc: raise SystemExit(f'rankup failed {tag}')
            required = [P.student_dir(a) / 'result.json' for a in ('hs', 'hu', 'hdtm', 'hdtd', 'pce', 'rankup3d')]
            if not all(p.is_file() for p in required):
                raise SystemExit(f'missing smoke result {tag}')
            ok.append(tag)
    (A / 'm1_v2_final/_smoke_all/SMOKE_RESULTS.json').write_text(
        json.dumps({'status': 'PASS', 'combos': ok, 'test_only': True}, indent=2) + '\n')
    print('SMOKE_ALL_PASS', ok)


if __name__ == '__main__':
    main()
