"""Exact release gate for the 250-label H-U run."""
import hashlib
import json
import subprocess
from pathlib import Path

A = Path('/root/autodl-tmp/rankup_project')
REPO = Path(__file__).resolve().parents[1]
NS = A / 'm1_clean_final'
GATES = NS / 'model_gates'
RELEASE = NS / 'HU_250_RELEASE.json'


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def release_valid():
    prev = GATES / 'pce_250_AUDIT.json'
    pre_path = GATES / 'hu_250_PREFLIGHT.json'
    try:
        release = json.loads(RELEASE.read_text())
        audit = json.loads(prev.read_text())
        pre = json.loads(pre_path.read_text())
        head = subprocess.check_output(['git','-C',str(REPO),'rev-parse','HEAD'], text=True).strip()
        if (release.get('approved') is not True or release.get('model') != 'hu' or
                release.get('budget') != 250 or release.get('previous_model') != 'pce' or
                release.get('previous_budget') != 250):
            return False, 'release identity mismatch'
        if release.get('previous_audit_sha256') != sha(prev) or release.get('next_preflight_sha256') != sha(pre_path):
            return False, 'gate record hash mismatch'
        if (audit.get('PASS') is not True or audit.get('model') != 'pce' or
                audit.get('budget') != 250 or audit.get('n_units') != 15):
            return False, 'previous audit not PASS'
        if (pre.get('PASS') is not True or pre.get('model') != 'hu' or
                pre.get('budget') != 250 or pre.get('git_commit') != head):
            return False, 'preflight not PASS or code changed'
        files = {
            'train_script_sha256': REPO / 'src/baselines/train_hist.py',
            'point_teacher_script_sha256': REPO / 'tools/train_point_teacher.py',
            'target_script_sha256': REPO / 'tools/make_targets_phase2.py',
            'runner_sha256': REPO / 'tools/run_phase2.py',
            'guard_sha256': REPO / 'tools/phase2_guard.py',
            'status_sha256': REPO / 'tools/clean_status.py',
            'protocol_sha256': REPO / 'src/hdtm/budget_protocol.py',
            'dataset_manifest_sha256': A / 'data/emobank_protocol_v2_clean/HASHES.json',
            'uvr_weight_sha256': A / 'pretrained/roberta-base-uvr-clean/model.safetensors',
        }
        for field, path in files.items():
            if pre.get(field) != sha(path):
                return False, f'{field} changed after preflight'
        if not (A / 'm1_v2_final/SUPERVISOR_STOP').exists() or (A / 'm1_v2_final/MAINTENANCE').exists():
            return False, 'STOP/MAINTENANCE state changed'
        return True, 'PASS'
    except Exception as exc:
        return False, f'release missing/invalid: {exc}'
