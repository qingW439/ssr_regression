"""Immutable release gate for one clean core model at one label budget."""
import hashlib
import json
import subprocess
from pathlib import Path

A = Path('/root/autodl-tmp/rankup_project')
REPO = Path(__file__).resolve().parents[1]
NS = A / 'm1_clean_final'
GATES = NS / 'model_gates'
RELEASE = NS / 'CORE_USER_RELEASE.json'
PREVIOUS = {
    (250, 'hs'): (500, 'rcus'),
    (250, 'hdtm'): (250, 'hs'),
    (250, 'pce'): (250, 'hdtm'),
    (1000, 'hs'): (250, 'rcus'),
    (1000, 'hdtm'): (1000, 'hs'),
    (1000, 'pce'): (1000, 'hdtm'),
}
SCRIPTS = {
    'hs': REPO / 'src/baselines/train_hist.py',
    'hdtm': REPO / 'src/hdtm/train_hdt.py',
    'pce': REPO / 'src/hdtm/train_hdt.py',
}


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def release_valid(model, budget):
    """Validate a recorded previous audit and exact current preflight."""
    previous = PREVIOUS.get((budget, model))
    if previous is None:
        return False, 'unsupported budget/model gate'
    prev_budget, prev_model = previous
    audit_path = GATES / f'{prev_model}_{prev_budget}_AUDIT.json'
    pre_path = GATES / f'{model}_{budget}_PREFLIGHT.json'
    try:
        release = json.loads(RELEASE.read_text())
        audit = json.loads(audit_path.read_text())
        pre = json.loads(pre_path.read_text())
        head = subprocess.check_output(['git', '-C', str(REPO), 'rev-parse', 'HEAD'], text=True).strip()
        if (release.get('approved') is not True or release.get('model') != model or
                release.get('budget') != budget or release.get('previous_model') != prev_model or
                release.get('previous_budget') != prev_budget):
            return False, 'release identity mismatch'
        if (release.get('previous_audit_sha256') != sha(audit_path) or
                release.get('next_preflight_sha256') != sha(pre_path)):
            return False, 'gate record hash mismatch'
        if (audit.get('PASS') is not True or audit.get('model') != prev_model or
                audit.get('budget') != prev_budget or audit.get('n_units') != 15):
            return False, 'previous audit not PASS'
        if (pre.get('PASS') is not True or pre.get('model') != model or
                pre.get('budget') != budget or pre.get('git_commit') != head):
            return False, 'preflight not PASS or code changed'
        files = {
            'train_script_sha256': SCRIPTS[model],
            'runner_sha256': REPO / 'tools/run_clean_core.py',
            'status_sha256': REPO / 'tools/clean_status.py',
            'protocol_sha256': REPO / 'src/hdtm/budget_protocol.py',
            'dataset_manifest_sha256': A / 'data/emobank_protocol_v2_clean/HASHES.json',
            'uvr_weight_sha256': A / 'pretrained/roberta-base-uvr-clean/model.safetensors',
        }
        if model in ('hdtm', 'pce'):
            files['teacher_script_sha256'] = REPO / 'src/hdtm/train_teacher_hist.py'
            files['fusion_script_sha256'] = REPO / 'src/hdtm/make_fused_fold.py'
        if model == 'pce':
            files['pretrain_script_sha256'] = REPO / 'src/hdtm/pretrain_vad_repr.py'
        for field, path in files.items():
            if pre.get(field) != sha(path):
                return False, f'{field} changed after preflight'
        return True, 'PASS'
    except Exception as exc:
        return False, f'release missing/invalid: {exc}'
