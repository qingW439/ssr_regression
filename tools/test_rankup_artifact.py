#!/usr/bin/env python3
"""CPU unit test: RankUp-3D checkpoint/OOF/metadata validator."""
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import torch

A = Path('/root/autodl-tmp/rankup_project')
REPO = A / 'ssr_regression'
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / 'src/hdtm'))
sys.path.insert(0, str(REPO / 'tools'))
from budget_protocol import BudgetProtocol  # noqa: E402
from artifact_meta import build_meta, meta_json, config_sha  # noqa: E402
from initialization import resolve_init  # noqa: E402
from lb250_status import check_run, _ccc  # noqa: E402

DIMS = ('V', 'A', 'D')


def main():
    base = A / 'm1_v2_final/_cpu_rankup'
    if base.exists():
        shutil.rmtree(base)
    os.environ['SSR_V2_NAMESPACE'] = str(base)
    P = BudgetProtocol(500, 0, 1, protocol='v2', init='raw')
    init = resolve_init('raw', 'v2')
    hold = P.outer_hold_ids()
    rng = np.random.default_rng(11)
    Y = rng.uniform(0, 1, (len(hold), 3)).astype(np.float32)
    Pm = np.clip(Y + rng.normal(0, 0.08, Y.shape), 0, 1).astype(np.float32)
    mae = float(np.mean([np.abs(Pm[:, i] - Y[:, i]).mean() * 4 for i in range(3)]))
    ccc = float(np.mean([_ccc(Y[:, i], Pm[:, i]) for i in range(3)]))
    run = base / 'run'
    run.mkdir(parents=True)
    cfg = {'out': str(run), 'steps': 160, 'p1_steps': 3200,
           'budget': 500, 'seed': 0, 'fold': 1, 'protocol': 'v2',
           'init': 'raw', 'device': 'cuda', 'batch_size': 16,
           'p1_batch_size': 16, 'p1_lr': 1e-5, 'lr': 5e-6,
           'weight_decay': 0.01}
    meta = build_meta(P, init_kind='raw', init_sha256=init.weight_sha256, target='gauss',
                      config_sha256=config_sha(cfg), model='RankUp-3D')
    import pandas as pd
    df = pd.DataFrame({'id': hold, 'fold': P.fold})
    for i, d in enumerate(DIMS):
        df[f'y_{d}'] = Y[:, i]; df[f'raw_{d}'] = Pm[:, i]
    df.to_parquet(run / 'oof_predictions.parquet', index=False)
    rep = {'model': 'RankUp-3D', 'budget': 500, 'seed': 0, 'fold': 1, 'meta': meta,
           'n_train': 400, 'n_hold': 100, 'n_unlabeled': 6000,
           'metrics': {'mae': mae, 'ccc': ccc},
           'config': cfg}
    (run / 'result.json').write_text(json.dumps(rep))
    torch.save({'model': {}, 'meta': meta_json(meta), 'budget': 500, 'seed': 0, 'fold': 1,
                'init_kind': 'raw', 'init_sha256': init.weight_sha256,
                'steps': 160, 'p1_steps': 3200}, run / 'checkpoint.pth')
    issues = check_run(P, 'rankup3d', run_dir=run)
    assert not issues, issues
    ck = torch.load(run / 'checkpoint.pth', weights_only=False)
    bad = dict(json.loads(ck['meta'])); bad['budget'] = 250
    torch.save({**ck, 'meta': meta_json(bad)}, run / 'checkpoint.pth')
    assert any('metadata budget' in x or 'budget' in x for x in check_run(P, 'rankup3d', run_dir=run)), \
        'tampered checkpoint must be rejected'
    (run / 'checkpoint.pth').unlink()
    assert any('missing checkpoint' in x for x in check_run(P, 'rankup3d', run_dir=run))
    shutil.rmtree(base)
    print('RANKUP_ARTIFACT_TEST_PASS')


if __name__ == '__main__':
    main()
