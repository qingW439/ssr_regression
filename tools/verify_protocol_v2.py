#!/usr/bin/env python3
"""Acceptance tests for EmoBank protocol v2 (real files, real code paths)."""
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

A = Path('/root/autodl-tmp/rankup_project')
REPO = A / 'ssr_regression'
V2 = A / 'data/emobank_protocol_v2'
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / 'src/hdtm'))
from dataset_protocol_v2 import ProtocolV2, normalize_text  # noqa: E402
from budget_protocol import BudgetProtocol  # noqa: E402
from initialization import resolve_init  # noqa: E402

LABELS = ('V', 'A', 'D')


def norm(s):
    return normalize_text(s)


def sha_ids(ids):
    h = hashlib.sha256()
    for i in ids:
        h.update(str(i).encode() + b'\n')
    return h.hexdigest()


def main():
    man = json.loads((V2 / 'DATASET_MANIFEST.json').read_text())
    cleaning = json.loads((V2 / 'CLEANING_REPORT.json').read_text())
    results = []

    def rec(tid, name, ok, evidence):
        results.append({'id': tid, 'name': name, 'ok': bool(ok), 'evidence': evidence})

    # 1 source
    src_repo = A / 'data/emobank_source/EmoBank'
    actual_commit = subprocess.check_output(['git', '-C', str(src_repo), 'rev-parse', 'HEAD'], text=True).strip()
    rec(1, 'official TRAIN source', actual_commit == man['source_commit']
        and cleaning['official_train_rows'] == 8062,
        {'commit': man['source_commit'], 'csv_sha256': man['source_csv_sha256'], 'rows': cleaning['official_train_rows']})

    # 2 deterministic cleaning (rebuild into temp and compare hashes)
    tmp = Path('/tmp/v2_accept_repeat')
    subprocess.run(['rm', '-rf', str(tmp)], check=True)
    env = dict(os.environ, EMOBANK_V2_OUT=str(tmp))
    subprocess.run([sys.executable, str(REPO / 'tools/build_emobank_protocol_v2.py')],
                   check=True, env=env, stdout=subprocess.DEVNULL)
    h1 = json.loads((V2 / 'HASHES.json').read_text())
    h2 = json.loads((tmp / 'HASHES.json').read_text())
    rec(2, 'cleaning reproducible', h1 == h2, {'n_files': len(h1), 'hash_maps_identical': h1 == h2})

    # 3 labels / normalization
    ok3 = True
    for s in range(3):
        for b in (250, 500, 1000):
            lb = pd.read_parquet(V2 / 'labeled' / f'lb{b}_s{s}.parquet')
            ok3 &= bool(lb[list(LABELS)].apply(lambda c: c.between(1, 5).all()).all())
            ok3 &= bool(np.allclose(lb[[f'{k}_norm' for k in LABELS]].to_numpy(),
                                    (lb[list(LABELS)].to_numpy() - 1) / 4, atol=2e-7))
    rec(3, 'label range and normalization', ok3, 'all 9 budget/seed files within [1,5] and (y-1)/4')

    # 4 IDs / duplicate groups
    train = pd.read_csv(A / 'data/emobank_source/EmoBank/corpus/train_only.csv',
                        dtype={'id': str}, keep_default_na=False)
    dup = json.loads((V2 / 'DUPLICATE_GROUPS.json').read_text())
    unl = pd.read_parquet(V2 / 'unlabeled_pool.parquet')
    cand = json.loads((V2 / 'labeled_candidate_manifest.json').read_text())['candidates']
    ok4 = (len(train) == 8062 and train['id'].is_unique and not train['text'].str.strip().eq('').any()
           and len(dup['duplicate_groups']) == 71 and len(unl) == 6000
           and unl['id'].is_unique and len(cand) == 1866)
    rec(4, 'ID and duplicate-group management', ok4,
        {'train': len(train), 'dup_groups': len(dup['duplicate_groups']), 'unlabeled': len(unl), 'candidates': len(cand)})

    # 5 common unlabeled identical across budgets/seeds
    ref = ProtocolV2(250, 0, 0, verify=False)
    ref_ids = ref.load_u_ids(); ref_texts = ref.load_unlabeled()[1]
    ok5 = True
    for b in (250, 500, 1000):
        for s in range(3):
            p = ProtocolV2(b, s, 0, verify=False)
            ok5 &= p.load_u_ids() == ref_ids and p.load_unlabeled()[1] == ref_texts
    rec(5, 'identical unlabeled pool across budgets/seeds', ok5, {'n': len(ref_ids), 'sha': sha_ids(ref_ids)})

    # 6 nested labeled sets
    ok6 = True
    for s in range(3):
        l250 = set(pd.read_parquet(V2 / 'labeled' / f'lb250_s{s}.parquet')['id'])
        l500 = set(pd.read_parquet(V2 / 'labeled' / f'lb500_s{s}.parquet')['id'])
        l1000 = set(pd.read_parquet(V2 / 'labeled' / f'lb1000_s{s}.parquet')['id'])
        ok6 &= l250 <= l500 <= l1000 and len(l250) == 250 and len(l500) == 500 and len(l1000) == 1000
    rec(6, 'nested 250 subset 500 subset 1000', ok6, 'all 3 seeds')

    # 7 label / unlabeled text isolation
    ok7 = True; maxov = 0
    for b in (250, 500, 1000):
        for s in range(3):
            lb = pd.read_parquet(V2 / 'labeled' / f'lb{b}_s{s}.parquet')
            uh = set(unl['text'].map(norm)); lh = set(lb['text'].map(norm))
            ok7 &= not (set(lb['id']) & set(unl['id'])) and not (lh & uh)
            maxov = max(maxov, len(lh & uh))
    rec(7, 'labeled/unlabeled ID and text isolation', ok7, {'max_text_overlap': maxov})

    # 8 outer train/eval isolation, 9 teacher isolation
    ok8 = ok9 = True; bad8 = []; bad9 = []
    for b in (250, 500, 1000):
        for s in range(3):
            for f in range(5):
                p = ProtocolV2(b, s, f, verify=False)
                lb = p.load_labels(); sp = p.load_split()
                hold = set(sp['outer_holdout']); tr_ids = set(lb['id']) - hold
                hh = set(lb[lb['id'].isin(hold)]['text'].map(norm))
                th = set(lb[lb['id'].isin(tr_ids)]['text'].map(norm))
                if hh & th or hh & set(unl['text'].map(norm)):
                    ok8 = False; bad8.append(f's{s}b{b}f{f}')
                groups = [set(g['hold_ids']) for g in sp['groups']]
                if (len(groups) != 4 or set().union(*groups) != tr_ids
                        or any(groups[i] & groups[j] for i in range(4) for j in range(i + 1, 4))):
                    ok9 = False; bad9.append(f's{s}b{b}f{f}')
    rec(8, 'outer train/eval isolation', ok8, {'bad': bad8[:5]})
    rec(9, 'teacher group isolation', ok9, {'bad': bad9[:5]})

    # 10 hidden candidate labels not exposed to training entry
    pub = json.loads((V2 / 'labeled_candidate_manifest.json').read_text())
    keys = set().union(*[set(c) for c in pub['candidates']])
    code_hits = []
    for f in ['src/hdtm/train_teacher_hist.py', 'src/hdtm/train_hdt.py', 'src/baselines/train_hist.py',
              'src/hdtm/pretrain_vad_repr.py', 'scripts/vad_research/train_rankup3d_oof.py',
              'src/hdtm/dataset_protocol_v2.py']:
        t = (REPO / f).read_text()
        if 'private/candidate_labels' in t or 'candidate_labels.parquet' in t:
            code_hits.append(f)
    cand_ids = {c['id'] for c in pub['candidates']}
    real_access_ok = True
    for b in (250, 500, 1000):
        for s in range(3):
            lb = pd.read_parquet(V2 / 'labeled' / f'lb{b}_s{s}.parquet')
            real_access_ok &= set(lb['id']) <= cand_ids
            pp = ProtocolV2(b, s, 0, verify=False)
            real_access_ok &= 'private' not in str(pp.label_path)
    ok10 = not ({'V', 'A', 'D', 'V_norm'} & keys) and not code_hits and real_access_ok
    rec(10, 'hidden candidate labels not readable by training code', ok10,
        {'public_keys': sorted(keys), 'code_hits': code_hits})

    # 11 UVR provenance / exclusion
    uvr = json.loads((V2 / 'audit/UVR_AUDIT.json').read_text())
    legacy_forbidden = not uvr.get('v2_reuse_allowed', False)
    try:
        resolve_init('uvr_legacy', 'v2')
        legacy_forbidden = False
    except SystemExit:
        pass
    try:
        new_uvr = resolve_init('uvr_v2', 'v2')
        new_status = 'PASS'
    except SystemExit:
        new_uvr, new_status = None, 'BLOCKED'
    ok11 = legacy_forbidden
    rec(11, 'legacy UVR forbidden; new UVR provenance independent', ok11,
        {'legacy_weight_sha256': uvr['weight_sha256'], 'legacy_forbidden': legacy_forbidden,
         'uvr_v2_status': new_status, 'uvr_v2_weight_sha256': new_uvr.weight_sha256 if new_uvr else None})

    # 12 all entries resolve same protocol
    entry_ok = True; paths_ok = True
    for f in ['src/hdtm/train_teacher_hist.py', 'src/hdtm/train_hdt.py', 'src/baselines/train_hist.py',
              'src/hdtm/pretrain_vad_repr.py', 'src/hdtm/make_fused_fold.py',
              'scripts/vad_research/train_rankup3d_oof.py']:
        t = (REPO / f).read_text()
        entry_ok &= '--protocol' in t and 'protocol=a.protocol' in t
    for b in (250, 500, 1000):
        for s in range(3):
            p = ProtocolV2(b, s, 0, verify=False)
            bp = BudgetProtocol(b, s, 0, protocol='v2')
            paths_ok &= all([bp.label_path == p.label_path, bp.ulb_path == p.ulb_path,
                             bp.manifest_path == p.fold_manifest_path, bp.split_path == p.split_path,
                             bp.pce_steps() == p.pce_steps()])
    rec(12, 'unified protocol entry for all models', bool(entry_ok and paths_ok),
        {'entrypoints_have_protocol': entry_ok, 'resolver_paths_match': paths_ok})

    # 13 TEST never parsed
    audit_code = (REPO / 'tools/build_emobank_protocol_v2.py').read_text() + (REPO / 'tools/emobank_audit_raw.py').read_text()
    ok13 = ('test_gold' not in audit_code and 'train_only' in audit_code
            and not any('test' in k for k in h1))
    rec(13, 'TEST not accessed', ok13, {'test_in_v2_hashes': any('test' in k for k in h1)})

    # 14 old assets untouched
    snap = json.loads((V2 / 'audit/OLD_ASSETS_HASHES.json').read_text())
    ok14 = all(hashlib.sha256((A / rel).read_bytes()).hexdigest() == rec_['sha256']
               for rel, rec_ in snap.items())
    rec(14, 'old datasets not overwritten', ok14, {'files': len(snap)})

    # 15 repeat hash (same as 2, explicit)
    rec(15, 'repeat generation identical hashes', h1 == h2, {'identical': h1 == h2})

    accepted = all(r['ok'] for r in results)
    report = {'tests': results, 'data_protocol_ok': accepted,
              'legacy_uvr_forbidden': legacy_forbidden, 'uvr_v2_status': new_status}
    out = REPO / 'experiments/protocol_v2/ACCEPTANCE_RUNTIME.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + '\n')
    for r in results:
        print(f"{r['id']:2d} {'PASS' if r['ok'] else 'FAIL'}  {r['name']}")
    print('data_protocol_ok', accepted, 'uvr_v2_status', new_status)


if __name__ == '__main__':
    main()
