#!/usr/bin/env python3
"""CPU data gate for protocol v2: 45 units, 180 teacher splits, init and cache binding."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

A = Path('/root/autodl-tmp/rankup_project')
REPO = A / 'ssr_regression'
V2 = A / 'data/emobank_protocol_v2'
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / 'src/hdtm'))
sys.path.insert(0, str(REPO / 'tools'))
from dataset_protocol_v2 import ProtocolV2, normalize_text  # noqa: E402
from budget_protocol import BudgetProtocol, assert_v2_output  # noqa: E402
from initialization import resolve_init  # noqa: E402
from artifact_meta import build_meta, validate_meta, sha_ids  # noqa: E402
from lb250_status import check_teacher  # noqa: E402

DIMS = ('V', 'A', 'D')


def sha_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for c in iter(lambda: f.read(1 << 20), b''):
            h.update(c)
    return h.hexdigest()


def main():
    man = json.loads((V2 / 'DATASET_MANIFEST.json').read_text())
    report = {'DATA_PROTOCOL_VALID': True, 'INITIALIZATION_VALID': True,
              'CACHE_BINDING_VALID': True, 'TRAINING_ENTRY_VALID': True, 'details': {}}
    units = [(b, s, f) for b in (250, 500, 1000) for s in range(3) for f in range(5)]
    ref_ids = ProtocolV2(250, 0, 0, verify=False).load_u_ids()
    ref_texts = ProtocolV2(250, 0, 0, verify=False).load_unlabeled()[1]
    paths = {'teacher': [], 'fused': [], 'pce': [], 'student': []}
    n_teacher = 0
    for b, s, f in units:
        p = ProtocolV2(b, s, f)
        r = p.validate()
        assert r['n_unlabeled'] == 6000
        assert p.load_u_ids() == ref_ids and p.load_unlabeled()[1] == ref_texts
        lb = p.load_labels()
        assert len(lb) == b
        for j in range(4):
            tr, ho, _ = p.teacher_unit(j)
            assert len(tr) + len(ho) == b - b // 5
            assert not set(tr['id']) & set(ho['id'])
            assert len(ho) == (b - b // 5) // 4
            n_teacher += 1
        paths['teacher'] += [p.teacher_path(j) for j in range(4)]
        paths['fused'].append(p.fused_path())
        paths['pce'].append(p.pretrain_path('pce'))
        for arm in ('hs', 'hdtm', 'hdte', 'pce'):
            paths['student'].append(p.student_dir(arm))
    for k, v in paths.items():
        assert len(v) == len(set(v)), f'duplicate {k} paths'
    report['details']['units'] = len(units)
    report['details']['teacher_splits'] = n_teacher
    report['details']['unique_paths'] = {k: len(set(v)) for k, v in paths.items()}

    # source hash / TRAIN-only file
    train_only = A / 'data/emobank_source/EmoBank/corpus/train_only.csv'
    full = A / 'data/emobank_source/EmoBank/corpus/emobank.csv'
    assert sha_file(full) == man['source_csv_sha256']
    assert train_only.is_file() and len(pd.read_csv(train_only)) == 8062
    report['details']['train_only_sha256'] = sha_file(train_only)

    # initialization resolver
    raw = resolve_init('raw', 'v2')
    assert raw.weight_sha256 and raw.path.is_dir()
    try:
        resolve_init('uvr_legacy', 'v2')
        raise AssertionError('legacy UVR was accepted for v2')
    except SystemExit:
        pass
    try:
        resolve_init('uvr_v2', 'v2')
        report['UVR_V2_STATUS'] = 'PASS'
    except SystemExit:
        report['UVR_V2_STATUS'] = 'BLOCKED'
    assert resolve_init('uvr_legacy', 'v1').kind == 'uvr_legacy'
    report['details']['raw_sha256'] = raw.weight_sha256

    # cache path includes budget/init/target and differs across budgets
    p250 = ProtocolV2(250, 0, 1, verify=False)
    p500 = ProtocolV2(500, 0, 1, verify=False)
    assert p250.teacher_path(0) != p500.teacher_path(0)
    assert 'lb250' in str(p250.teacher_path(0)) and 'lb500' in str(p500.teacher_path(0))
    assert 'init-raw' in str(p250.teacher_path(0)) and 'target-gauss' in str(p250.teacher_path(0))
    assert p250.teacher_path(0) != p250.teacher_path(0, init='uvr_v2')

    # metadata binding: valid then tampered
    p = BudgetProtocol(500, 0, 1, protocol='v2')
    meta = build_meta(p, init_sha256=raw.weight_sha256, target='gauss', teacher=0,
                      config_sha256='test')
    validate_meta(meta, p, {'teacher': 0, 'target': 'gauss', 'init_sha256': raw.weight_sha256}, name='test')
    bad = dict(meta); bad['budget'] = 250
    try:
        validate_meta(bad, p, {'teacher': 0}, name='bad')
        raise AssertionError('wrong budget meta accepted')
    except SystemExit:
        pass
    bad = dict(meta); bad['uids_sha256'] = '0' * 64
    try:
        validate_meta(bad, p, {}, name='bad')
        raise AssertionError('wrong uid hash accepted')
    except SystemExit:
        pass

    # output guard: real path membership
    try:
        assert_v2_output('v2', '/tmp/not_v2/out')
        raise AssertionError('guard accepted foreign path')
    except SystemExit:
        pass
    assert_v2_output('v2', str(A / 'm1_v2_final/lb500/init-raw/target-gauss/teachers'))

    # training entries: imports + resolve + real model initialization
    entries = ['src/hdtm/train_teacher_hist.py', 'src/hdtm/train_hdt.py',
               'src/baselines/train_hist.py', 'src/hdtm/pretrain_vad_repr.py',
               'src/hdtm/make_fused_fold.py', 'scripts/vad_research/train_rankup3d_oof.py']
    for f in entries:
        t = (REPO / f).read_text()
        assert 'resolve_init' in t and 'protocol=a.protocol' in t
        if f in entries[:4]:
            assert "ap.add_argument('--init'" in t and 'init.path).to(dev)' in t
        assert 'roberta-base-simcse' not in t, f'legacy UVR still hard-coded in {f}'
        assert 'protocol=a.protocol, init=a.init' in t or 'protocol=a.protocol, init=a.init, target=' in t
    from transformers import AutoModel
    m1 = AutoModel.from_pretrained(str(raw.path), local_files_only=True)
    h1 = hashlib.sha256(b''.join(v.detach().cpu().numpy().tobytes() for k, v in m1.state_dict().items() if not k.startswith('pooler'))).hexdigest()
    m2 = AutoModel.from_pretrained(str(raw.path), local_files_only=True)
    h2 = hashlib.sha256(b''.join(v.detach().cpu().numpy().tobytes() for k, v in m2.state_dict().items() if not k.startswith('pooler'))).hexdigest()
    assert h1 == h2
    report['details']['model_state_hash'] = h1
    report['details']['entrypoints'] = len(entries)

    # incomplete artifact rejection: status tool on a missing unit path
    bp = BudgetProtocol(500, 0, 1, protocol='v2')
    assert check_teacher(bp, 0), 'missing teacher should be rejected'

    report['DATA_PROTOCOL_VALID'] = True
    report['INITIALIZATION_VALID'] = True
    report['CACHE_BINDING_VALID'] = True
    report['TRAINING_ENTRY_VALID'] = True
    import torch
    report['GPU_AVAILABLE'] = bool(Path('/dev/nvidia0').exists() and torch.cuda.is_available())
    try:
        resolve_init('uvr_v2', 'v2')
        report['UVR_V2_READY'] = True
    except SystemExit:
        report['UVR_V2_READY'] = False
    report['CPU_GATE_PASS'] = all(report[k] for k in ('DATA_PROTOCOL_VALID', 'INITIALIZATION_VALID',
                                                     'CACHE_BINDING_VALID', 'TRAINING_ENTRY_VALID'))
    report['all_true'] = report['CPU_GATE_PASS'] and report['GPU_AVAILABLE'] and report['UVR_V2_READY']
    out = REPO / 'experiments/protocol_v2/DATA_GATE_REPORT.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
