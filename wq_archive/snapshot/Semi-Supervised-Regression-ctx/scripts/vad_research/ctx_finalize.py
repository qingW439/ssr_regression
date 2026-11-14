#!/usr/bin/env python3
"""Finalize RESEARCH_0003 CxT: write summary + append run_history (append-only, flock)."""
import fcntl
import hashlib
import json
import subprocess
import time
from pathlib import Path

ROOT = Path('/root/autodl-tmp/rankup_project')
WORK = ROOT / 'Semi-Supervised-Regression-ctx'
HIST = ROOT / 'Semi-Supervised-Regression-comp2/outputs/auto_search/run_history.jsonl'
GATE0 = WORK / 'outputs/ctx/ctx_gate0.json'
SUM = WORK / 'outputs/ctx/ctx_summary.json'
PREREG = WORK / 'docs/M1_CTX_PREREG_20261105.md'
TRAIN = WORK / 'scripts/vad_research/train_ctx_fold.py'
GATE = WORK / 'scripts/vad_research/ctx_gate0.py'


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    summary = json.loads(SUM.read_text())
    gate0 = json.loads(GATE0.read_text())
    git = subprocess.check_output(['git', '-C', str(WORK), 'rev-parse', 'HEAD'], text=True).strip()
    status = subprocess.check_output(['git', '-C', str(WORK), 'status', '--short'], text=True).strip()
    config_hash = 'sha256:' + sha(PREREG)  # prereg fixes the single configuration
    code_hash = hashlib.sha256((sha(TRAIN) + sha(GATE)).encode()).hexdigest()
    ts = time.strftime('%Y-%m-%dT%H:%M:%S+08:00')
    arm_metrics = {}
    for arm in ('none', 'real', 'random'):
        arm_metrics[arm] = json.loads((WORK / f'outputs/ctx/seed0_fold0/{arm}/ctx_metrics.json').read_text())

    summary.update({
        'run_ids': ['R20261105-RESEARCH0003-CTX-GATE0', 'R20261105-RESEARCH0003-CTX-PILOT'],
        'timestamp': ts,
        'git_commit': git,
        'git_status': status.splitlines(),
        'prereg_sha256': sha(PREREG),
        'train_script_sha256': sha(TRAIN),
        'gate0_script_sha256': sha(GATE),
        'config_hash': config_hash,
        'code_hash': code_hash,
        'base_ckpt': arm_metrics['none']['base_ckpt'],
        'base_ckpt_sha256': arm_metrics['none']['base_ckpt_sha256'],
        'coverage': arm_metrics['real']['coverage'],
        'stop_reason': ('real context degraded OOF Macro-MAE by +0.02311 and CCC by -0.08904 vs the '
                        'matched target-only control; random cross-document context also degraded '
                        '(+0.02955 MAE, -0.11357 CCC); A-dim R2 -0.102. Clear NO-GO at the bounded '
                        'seed0/fold0 pilot; no seeds 1/2, no further context/lr/weight scan.'),
        'artifacts': [
            str(GATE0),
            str(SUM),
            str(PREREG),
            str(TRAIN),
            str(GATE),
            str(WORK / 'scripts/vad_research/ctx_summarize.py'),
            str(WORK / 'outputs/ctx/seed0_fold0/none/oof_predictions.parquet'),
            str(WORK / 'outputs/ctx/seed0_fold0/real/oof_predictions.parquet'),
            str(WORK / 'outputs/ctx/seed0_fold0/random/oof_predictions.parquet'),
        ],
        'history_path': str(HIST),
        'no_dev_test_access': True,
        'gpu_lock': 'Supervisor held /root/autodl-tmp/rankup_project/supervisor_gpu.lock; worker did not re-acquire it and ran no flock-wrapped GPU command.',
    })
    SUM.write_text(json.dumps(summary, indent=2) + '\n')

    g0 = {
        'run_id': 'R20261105-RESEARCH0003-CTX-GATE0',
        'candidate': 'CxT (Contextual unlabeled Text)',
        'info_source': "7562 unlabeled train sentences' local document context (prev/next text); no labels",
        'level': 'offline_gate',
        'status': 'diagnostic_pass',
        'exit_code': 0,
        'ts': ts,
        'command': 'python scripts/vad_research/ctx_gate0.py',
        'config_hash': config_hash,
        'git_commit': f'{git} (worktree m1/ctx, new branch)',
        'metrics': {
            'target_only': {k: gate0['target'][k] for k in ('mae', 'pearson', 'ccc', 'r2')},
            'target_plus_real_prev_next': {k: gate0['target+prev+next'][k] for k in ('mae', 'pearson', 'ccc', 'r2')},
            'target_plus_random_prev_next': {k: gate0['target+rand_prev+rand_next'][k] for k in ('mae', 'pearson', 'ccc', 'r2')},
            'coverage': gate0['_coverage'],
            'alpha': gate0['target+prev+next']['alpha'],
        },
        'matched_control': 'target-only frozen-feature ridge (diagnostic only)',
        'negative_control': 'cross-document random context, same format/budget',
        'stop_reason': None,
        'artifacts': [str(GATE0), str(GATE), str(PREREG)],
    }
    p = {
        'run_id': 'R20261105-RESEARCH0003-CTX-PILOT',
        'candidate': 'CxT (Contextual unlabeled Text)',
        'info_source': "documents' adjacent unlabeled sentence text as input context; 7562 unlabeled train sentences; no labels, no DEV/TEST",
        'level': 'seed0_fold0_pilot',
        'status': 'no_go',
        'exit_code': 0,
        'ts': ts,
        'command': ('python scripts/vad_research/train_ctx_fold.py --fold 0 --context {none,real,random} '
                    '... ; python scripts/vad_research/ctx_summarize.py'),
        'config_hash': config_hash,
        'code_hash': 'sha256:' + code_hash,
        'git_commit': f'{git} (worktree m1/ctx, new branch; dirty scripts per git status)',
        'metrics': {
            'none_raw': {k: summary['arms']['none']['raw'][k] for k in ('macro_mae', 'macro_pearson', 'macro_ccc', 'macro_r2')},
            'real_raw': {k: summary['arms']['real']['raw'][k] for k in ('macro_mae', 'macro_pearson', 'macro_ccc', 'macro_r2')},
            'random_raw': {k: summary['arms']['random']['raw'][k] for k in ('macro_mae', 'macro_pearson', 'macro_ccc', 'macro_r2')},
            'none_vrr': {k: summary['arms']['none']['vrr'][k] for k in ('macro_mae', 'macro_pearson', 'macro_ccc', 'macro_r2')},
            'real_vrr': {k: summary['arms']['real']['vrr'][k] for k in ('macro_mae', 'macro_pearson', 'macro_ccc', 'macro_r2')},
            'delta_real_vs_none': summary['delta_vs_matched_none']['real'],
            'delta_random_vs_none': summary['delta_vs_matched_none']['random'],
            'paired_bootstrap': summary['paired_bootstrap_vs_none'],
            'gate1_checks': summary['gate1_checks'],
            'coverage': summary['coverage'],
        },
        'matched_control': 'none: same UVR base.pth, same 96 steps/lr/optimizer/data order, target-only',
        'negative_control': 'random: cross-document context, same format/token budget',
        'stop_reason': summary['stop_reason'],
        'artifacts': summary['artifacts'],
    }
    lines = [json.dumps(g0, ensure_ascii=False), json.dumps(p, ensure_ascii=False)]
    with open(HIST, 'a', encoding='utf-8') as f:
        fcntl.flock(f.fileno(), fcntl.LOCK_EX)
        for line in lines:
            f.write(line + '\n')
            f.flush()
        fcntl.flock(f.fileno(), fcntl.LOCK_UN)
    n = sum(1 for _ in open(HIST, encoding='utf-8'))
    print('APPENDED', len(lines), 'lines; history_count', n)
    print(lines[1])


if __name__ == '__main__':
    main()
