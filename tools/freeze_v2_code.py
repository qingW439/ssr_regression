#!/usr/bin/env python3
"""Freeze the V2 core code/interface SHA set before resuming formal training."""
import hashlib
import json
import subprocess
from pathlib import Path

A = Path('/root/autodl-tmp/rankup_project')
R = A / 'ssr_regression'
FILES = [
    'src/hdtm/dataset_protocol_v2.py', 'src/hdtm/budget_protocol.py',
    'src/hdtm/initialization.py', 'src/hdtm/artifact_meta.py',
    'src/hdtm/train_teacher_hist.py', 'src/hdtm/make_fused_fold.py',
    'src/hdtm/train_hdt.py', 'src/hdtm/pretrain_vad_repr.py',
    'src/baselines/train_hist.py', 'scripts/vad_research/train_rankup3d_oof.py',
    'tools/make_hu_targets.py', 'tools/lb250_status.py',
    'tools/run_v2_formal_core.py', 'tools/run_m1_v2_all.py',
    'tools/supervise_m1_v2.py', 'tools/audit_v2_interfaces.py',
    'tools/audit_existing_v2.py', 'tools/test_v2_dispatch_matrix.py',
    'tools/run_v2_smoke_all.py', 'tools/start_m1_v2_supervisor.sh',
    'tools/freeze_v2_code.py', 'tools/test_v2_cpu_e2e.py',
    'tools/test_hu_target.py', 'tools/test_rankup_artifact.py',
    'tools/test_v2_oof_faults.py',
]


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for c in iter(lambda: f.read(1 << 20), b''):
            h.update(c)
    return h.hexdigest()


out = {}
for rel in FILES:
    p = R / rel
    out[rel] = sha(p) if p.is_file() else None
head = subprocess.check_output(['git', '-C', str(R), 'rev-parse', 'HEAD'], text=True).strip()
status = subprocess.check_output(['git', '-C', str(R), 'status', '--porcelain'], text=True).strip()
data = {'git_head': head, 'worktree_clean': not bool(status), 'files': out,
        'model_calculation_changed': False,
        'note': 'H-U target path and dispatch are interface-only fixes; no model/loss/hyperparameter change.'}
(A / 'm1_v2_final/FINAL_CODE_SHA256.json').write_text(json.dumps(data, indent=2) + '\n')
print(json.dumps({'head': head, 'clean': data['worktree_clean'], 'files': len(out)}, indent=2))

config_files = {
    'execution_manifest': A / 'm1_v2_final/EXECUTION_MANIFEST.json',
    'dataset_manifest': A / 'data/emobank_protocol_v2/DATASET_MANIFEST.json',
    'dataset_hashes': A / 'data/emobank_protocol_v2/HASHES.json',
}
config = {'git_head': head, 'files': {k: {'path': str(p), 'sha256': sha(p)} for k, p in config_files.items()}}
(A / 'm1_v2_final/FINAL_CONFIG_SHA256.json').write_text(json.dumps(config, indent=2) + '\n')
print(json.dumps({'config_sha': {k: v['sha256'] for k, v in config['files'].items()}}, indent=2))
