#!/usr/bin/env python3
"""Build H-U targets from the four-teacher mean continuous prediction."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

A = Path('/root/autodl-tmp/rankup_project')
REPO = A / 'ssr_regression'
V2 = A / 'data/emobank_protocol_v2'
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / 'src/hdtm'))
from budget_protocol import BudgetProtocol, assert_v2_output  # noqa: E402
from artifact_meta import build_meta, meta_json, validate_meta, sha_file  # noqa: E402
from initialization import resolve_init  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--protocol', choices=('v1', 'v2'), default='v2')
    ap.add_argument('--budget', type=int, choices=(250, 500, 1000), required=True)
    ap.add_argument('--seed', type=int, choices=(0, 1, 2), required=True)
    ap.add_argument('--fold', type=int, choices=(0, 1, 2, 3, 4), required=True)
    ap.add_argument('--init', choices=('raw', 'uvr_v2'), default='raw')
    ap.add_argument('--out', type=Path, default=None)
    a = ap.parse_args()

    init = resolve_init(a.init, a.protocol)
    P = BudgetProtocol(a.budget, a.seed, a.fold, protocol=a.protocol, init=a.init, target='gauss')
    out = (a.out or P.hu_target_path()).resolve()
    assert_v2_output(a.protocol, out)
    if out.exists():
        raise SystemExit(f'refusing to overwrite existing H-U target: {out}')
    fused = P.fused_path()
    z = np.load(fused, allow_pickle=True)
    fused_meta = json.loads(str(z['meta']))
    validate_meta(fused_meta, P, {'init_kind': a.init, 'target': 'gauss',
                                  'init_sha256': init.weight_sha256}, name='fused')
    uids = P.load_u_ids()
    if list(z['u_ids']) != uids:
        raise SystemExit('fused u_ids order differs from protocol')
    mean = np.asarray(z['u_value_mean'], dtype=np.float32)
    if mean.shape != (len(uids), 3):
        raise SystemExit(f'u_value_mean shape {mean.shape} != {(len(uids), 3)}')
    if not np.isfinite(mean).all() or mean.min() < 0 or mean.max() > 1:
        raise SystemExit('u_value_mean outside normalized [0,1] or nonfinite')
    teacher_sha = fused_meta.get('teacher_sha256')
    if not isinstance(teacher_sha, list) or len(teacher_sha) != 4:
        raise SystemExit('fused metadata lacks four teacher hashes')
    meta = build_meta(P, init_kind=a.init, init_sha256=init.weight_sha256, target='gauss',
                      kind='hu', target_source='u_value_mean',
                      fused_sha256=sha_file(fused), teacher_sha256=teacher_sha)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, u_ids=np.array(uids, dtype=object), target_raw=mean,
             fused_sha256=np.array(sha_file(fused)), teacher_sha256=np.array(teacher_sha),
             init_sha256=np.array(init.weight_sha256), meta=np.array(meta_json(meta)))
    print(json.dumps({'out': str(out), 'n': len(uids), 'shape': list(mean.shape),
                      'fused_sha256': sha_file(fused), 'init_sha256': init.weight_sha256}, indent=2))


if __name__ == '__main__':
    main()
