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
    'tools/audit_existing_v2.py', 'tools/v2_stage_recovery.py',
    'tools/test_v2_recovery_matrix.py', 'tools/test_v2_supervisor.py',
    'tools/test_v2_dispatch_matrix.py', 'tools/summarize_budget_v2.py',
    'tools/preflight_m1_v2.py', 'tools/recovery_drill_v2.py',
    'tools/hu_retrain_v2.py', 'tools/build_m1_v2_ledger.py',
    'tools/verify_smoke_artifacts.py',
    'tools/start_m1_v2_supervisor.sh', 'tools/run_m1_v2_all.sh',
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

config = {'git_head': head, 'worktree_clean': not bool(status),
          'budgets': [500, 250, 1000],
          'matrix': {'units_per_budget': 30, 'stages_per_budget': 390,
                     'teacher_runs_per_budget': 120, 'student_runs_per_budget': 180,
                     'pce_pretrain_per_budget': 30, 'fusion_per_budget': 30,
                     'hu_target_per_budget': 30},
          'files': {}}
config_files = [
    'm1_v2_final/EXECUTION_MANIFEST.json',
    'm1_v2_final/EXECUTION_MANIFEST_budget_500.json',
    'm1_v2_final/EXECUTION_MANIFEST_budget_250.json',
    'm1_v2_final/EXECUTION_MANIFEST_budget_1000.json',
    'm1_v2_final/INTERFACE_AUDIT.json',
    'm1_v2_final/EXISTING_ARTIFACTS_AUDIT.json',
    'm1_v2_final/_smoke_all/SMOKE_RESULTS.json',
    'm1_v2_final/SMOKE_VERIFIED.json',
    'm1_v2_final/SMOKE_RESULTS_FINAL.json',
    'm1_v2_final/PREFLIGHT_REPORT.json',
    'm1_v2_final/RECOVERY_DRILL.json',
    'm1_v2_final/HU_RECOVERY_RETRAIN.json',
    'data/emobank_protocol_v2/DATASET_MANIFEST.json',
    'data/emobank_protocol_v2/HASHES.json',
    'pretrained/roberta-base-uvr-v2/INIT_MANIFEST.json',
    'pretrained/roberta-base-uvr-v2/ACCESS_TRACE.json',
]
for rel in config_files:
    p = A / rel
    if p.is_file():
        config['files'][rel] = sha(p)
(A / 'm1_v2_final/FINAL_CONFIG_SHA256.json').write_text(json.dumps(config, indent=2) + '\n')
print(json.dumps({'head': head, 'clean': data['worktree_clean'], 'files': len(out),
                  'config_files': len(config['files'])}, indent=2))
