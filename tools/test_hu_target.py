#!/usr/bin/env python3
"""CPU unit test: H-U target generation and status validation."""
import os
import shutil
import sys
from pathlib import Path

import numpy as np

A = Path('/root/autodl-tmp/rankup_project')
REPO = A / 'ssr_regression'
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / 'src/hdtm'))
sys.path.insert(0, str(REPO / 'tools'))
from budget_protocol import BudgetProtocol  # noqa: E402
from artifact_meta import build_meta, meta_json, parse_meta, sha_file  # noqa: E402
from initialization import resolve_init  # noqa: E402
from lb250_status import check_hu_target  # noqa: E402
from hist_loss import decode_corrected  # noqa: E402
import torch  # noqa: E402


def main():
    base = A / 'm1_v2_final/_cpu_hu'
    if base.exists():
        shutil.rmtree(base)
    os.environ['SSR_V2_NAMESPACE'] = str(base)
    P = BudgetProtocol(500, 0, 1, protocol='v2', init='raw')
    init = resolve_init('raw', 'v2')
    uids = P.load_u_ids()
    rng = np.random.default_rng(7)
    q = torch.softmax(torch.randn(len(uids), 3, 20, generator=torch.Generator().manual_seed(7)), dim=-1)
    mean = decode_corrected(torch.log(q.clamp_min(1e-12))).numpy().astype(np.float32)
    fused = P.fused_path()
    fused.parent.mkdir(parents=True, exist_ok=True)
    fmeta = build_meta(P, init_kind='raw', init_sha256=init.weight_sha256, target='gauss',
                       teacher_sha256=['a' * 64] * 4)
    np.savez(fused, u_ids=np.array(uids, dtype=object), u_value_mean=mean,
             meta=np.array(meta_json(fmeta)))
    out = Path(P.hu_target_path)
    import runpy
    sys.argv = [str(REPO / 'tools/make_hu_targets.py'), '--budget', '500', '--seed', '0',
                '--fold', '1', '--init', 'raw', '--out', str(out)]
    runpy.run_path(str(REPO / 'tools/make_hu_targets.py'), run_name='__main__')
    z = np.load(out, allow_pickle=True)
    assert set(('u_ids', 'target_raw', 'fused_sha256', 'teacher_sha256', 'init_sha256', 'meta')).issubset(z.files)
    assert list(z['u_ids']) == uids
    assert z['target_raw'].shape == (len(uids), 3)
    meta = parse_meta(str(z['meta']))
    assert meta['kind'] == 'hu' and meta['target_source'] == 'u_value_mean'
    assert meta['fused_sha256'] == sha_file(fused)
    assert len(z['teacher_sha256']) == 4
    assert meta['init_sha256'] == init.weight_sha256
    issues = check_hu_target(P, out)
    assert not issues, issues
    bad = dict(meta); bad['fused_sha256'] = '0' * 64
    np.savez(out, u_ids=np.array(uids, dtype=object), target_raw=z['target_raw'],
             fused_sha256=z['fused_sha256'], teacher_sha256=z['teacher_sha256'],
             init_sha256=z['init_sha256'], meta=np.array(meta_json(bad)))
    assert check_hu_target(P, out), 'tampered fused sha must be rejected'
    shutil.rmtree(base)
    print('HU_TARGET_TEST_PASS')


if __name__ == '__main__':
    main()
