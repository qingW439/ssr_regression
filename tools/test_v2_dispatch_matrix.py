#!/usr/bin/env python3
"""Exercise the real formal dispatch loop without launching training processes."""
import collections
import contextlib
import io
import os
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import run_v2_formal_core as core

def main():
    commands = []
    calls = collections.Counter()
    def status(P, what, **kw):
        key = (P.budget, P.seed, P.fold, P.init_kind, what, tuple(sorted(kw.items())))
        calls[key] += 1
        return calls[key] > 1
    def run(cmd, log):
        commands.append(tuple(map(str, cmd)))
        return 0
    old_exists = Path.exists
    def exists(path):
        if str(path).endswith('/m1_v2_final/SUPERVISOR_STOP'):
            return False
        return old_exists(path)
    with tempfile.TemporaryDirectory(prefix='m1_dispatch_') as td:
        env = {'SSR_V2_NAMESPACE': td}
        with patch.dict(os.environ, env), patch.object(core, 'run', run), patch.object(core, 'status', status), \
             patch.object(core.fcntl, 'flock'), patch.object(Path, 'exists', exists), \
             patch.object(sys, 'argv', ['run_v2_formal_core.py', '--execute']), \
             patch('torch.cuda.is_available', return_value=True), contextlib.redirect_stdout(io.StringIO()):
            core.main()
        assert len(commands) == 1170, len(commands)
        labels = collections.Counter()
        seen = set()
        for cmd in commands:
            script = Path(cmd[1]).name
            args = dict(zip((cmd[i] for i in range(2, len(cmd)-1) if cmd[i].startswith('--')),
                            (cmd[i+1] for i in range(2, len(cmd)-1) if cmd[i].startswith('--'))))
            assert args['--protocol'] == 'v2'
            b, s, f, init = args['--budget'], args['--seed'], args['--fold'], args['--init']
            assert b in ('250','500','1000') and s in ('0','1','2') and f in ('0','1','2','3','4')
            assert init in ('raw','uvr_v2')
            outputs = [args[k] for k in ('--out','--out-dir') if k in args]
            for out in outputs:
                assert f'lb{b}/init-{init}/target-gauss' in out, out
                assert out.startswith(td), out
                assert out not in seen, out
                seen.add(out)
            if script == 'train_teacher_hist.py':
                assert args['--j'] in ('0','1','2','3')
                labels['teacher'] += 1
            elif script == 'make_fused_fold.py': labels['fused'] += 1
            elif script == 'make_hu_targets.py': labels['hu_target'] += 1
            elif script == 'train_hist.py':
                assert args['--arm'] in ('hs','hu')
                if args['--arm'] == 'hu':
                    assert args['--targets'].endswith(f'hu_targets_s{s}_f{f}.npz')
                labels[args['--arm']] += 1
            elif script == 'train_hdt.py':
                assert args['--arm'] in ('hdtm','hdtd')
                assert args['--fused'].endswith(f'B_s{s}_f{f}.npz')
                labels['pce_student' if '--encoder-init' in args else args['--arm']] += 1
            elif script == 'pretrain_vad_repr.py': labels['pce_pretrain'] += 1
            elif script == 'train_rankup3d_oof.py': labels['rankup3d'] += 1
            else: raise AssertionError(script)
        expected = {'teacher':360, 'fused':90, 'hu_target':90, 'hs':90, 'hu':90,
                    'hdtm':90, 'hdtd':90, 'pce_pretrain':90, 'pce_student':90, 'rankup3d':90}
        assert dict(labels) == expected, (labels, expected)
        print({'status':'PASS','units':90,'commands':len(commands),'counts':dict(labels),'test_only':True})
if __name__ == '__main__':
    main()
