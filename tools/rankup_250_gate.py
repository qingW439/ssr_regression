"""Exact source and predecessor gate for RankUp 250."""
import hashlib
import json
import subprocess
from pathlib import Path

A = Path('/root/autodl-tmp/rankup_project')
REPO = Path(__file__).resolve().parents[1]
NS = A / 'm1_clean_final'
GATES = NS / 'model_gates'
RELEASE = NS / 'RANKUP_250_RELEASE.json'

def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()

SOURCES = {
    'train_script_sha256': REPO / 'scripts/vad_research/train_rankup3d_oof.py',
    'target_script_sha256': REPO / 'tools/make_targets_phase2.py',
    'runner_sha256': REPO / 'tools/run_phase2.py',
    'guard_sha256': REPO / 'tools/phase2_guard.py',
    'status_sha256': REPO / 'tools/clean_status.py',
    'protocol_sha256': REPO / 'src/hdtm/budget_protocol.py',
    'dataset_manifest_sha256': A / 'data/emobank_protocol_v2_clean/HASHES.json',
    'uvr_weight_sha256': A / 'pretrained/roberta-base-uvr-clean/model.safetensors',
}

def release_valid():
    previous = GATES / 'hdtd_250_AUDIT.json'
    pre_path = GATES / 'rankup_250_PREFLIGHT.json'
    try:
        release = json.loads(RELEASE.read_text())
        audit = json.loads(previous.read_text())
        pre = json.loads(pre_path.read_text())
        head = subprocess.check_output(['git', '-C', str(REPO), 'rev-parse', 'HEAD'], text=True).strip()
        if not (release.get('approved') is True and release.get('model') == 'rankup'
                and release.get('budget') == 250 and release.get('previous_model') == 'hdtd'
                and release.get('previous_budget') == 250):
            return False, 'release identity mismatch'
        if release.get('previous_audit_sha256') != sha(previous) or release.get('next_preflight_sha256') != sha(pre_path):
            return False, 'audit/preflight hash mismatch'
        if not (audit.get('PASS') is True and audit.get('model') == 'hdtd'
                and audit.get('budget') == 250 and audit.get('n_units') == 15):
            return False, 'previous audit not PASS'
        if not (pre.get('PASS') is True and pre.get('model') == 'rankup'
                and pre.get('budget') == 250 and pre.get('git_commit') == head):
            return False, 'preflight not PASS or code changed'
        for field, path in SOURCES.items():
            if pre.get(field) != sha(path):
                return False, field + ' changed after preflight'
        if not (A / 'm1_v2_final/SUPERVISOR_STOP').is_file() or (A / 'm1_v2_final/MAINTENANCE').exists():
            return False, 'STOP/MAINTENANCE state changed'
        return True, 'PASS'
    except Exception as exc:
        return False, 'release missing/invalid: ' + str(exc)
