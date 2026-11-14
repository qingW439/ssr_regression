#!/usr/bin/env python3
"""Append one AMTM run_history entry under an exclusive file lock."""
import argparse
import datetime as dt
import fcntl
import hashlib
import json
import subprocess
from pathlib import Path

ROOT = Path('/root/autodl-tmp/rankup_project')
WORK = ROOT / 'Semi-Supervised-Regression-amtm'
HISTORY = ROOT / 'Semi-Supervised-Regression-comp2/outputs/auto_search/run_history.jsonl'
PREREG = WORK / 'docs/M1_AMTM_PREREG_20261106.md'
OUT = WORK / 'outputs/amtm'


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def git_info():
    try:
        commit = subprocess.run(['git', '-C', str(WORK), 'rev-parse', 'HEAD'],
                                capture_output=True, text=True, check=True).stdout.strip()
        dirty = bool(subprocess.run(['git', '-C', str(WORK), 'status', '--porcelain'],
                                    capture_output=True, text=True,
                                    check=True).stdout.strip())
        return commit, dirty
    except Exception:
        return None, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--phase', choices=('gate0', 'pilot'), required=True)
    ap.add_argument('--exit-code', type=int, default=0)
    ap.add_argument('--gpu-seconds', type=float, default=0.0)
    a = ap.parse_args()

    gate0 = json.loads((OUT / 'gate0/gate0.json').read_text())
    prereg_sha = sha256_file(PREREG)
    commit, dirty = git_info()
    ts = dt.datetime.now(dt.timezone(dt.timedelta(hours=8))).isoformat(timespec='seconds')

    if a.phase == 'gate0':
        run_id = 'R20261106-RESEARCH0013-AMTM-GATE0'
        status = 'diagnostic_pass' if gate0.get('gate0_pass') else 'no_go'
        diag = None
        diag_path = OUT / 'gate0/lmh_diag.json'
        if diag_path.exists():
            d = json.loads(diag_path.read_text())
            diag = {
                'raw_roberta_top5': d['raw_roberta']['top5'] / max(d['raw_roberta']['n'], 1),
                'simcse_top5': d['simcse']['top5'] / max(d['simcse']['n'], 1),
                'base_pth_top5': d['base_pth']['top5'] / max(d['base_pth']['n'], 1),
                'n_masks': d['n_masks'],
                'note': d['note'],
            }
        metrics = {
            'checks': gate0.get('checks'),
            'coverage': gate0.get('coverage'),
            'learnability': gate0.get('learnability'),
            'gradient': gate0.get('gradient'),
            'lmh_diagnostic': diag,
        }
        artifacts = [
            str(OUT / 'gate0/gate0.json'),
            str(OUT / 'gate0/run_config.json'),
            str(OUT / 'gate0/single_token_affect_vocab.tsv'),
            str(OUT / 'gate0/lmh_diag.json'),
            str(OUT / 'logs/amtm_gate0.log'),
            str(OUT / 'logs/amtm_lmh_diag.log'),
            str(WORK / 'docs/M1_AMTM_PREREG_20261106.md'),
            str(WORK / 'docs/M1_AMTM_RESULT_20261106.md'),
            str(WORK / 'scripts/vad_research/amtm_gate0.py'),
            str(WORK / 'scripts/vad_research/amtm_lmh_diag.py'),
        ]
        stop_reason = None
        if not gate0.get('gate0_pass'):
            failed = [k for k, v in (gate0.get('checks') or {}).items() if not v]
            stop_reason = ('Gate 0 failed on ' + ', '.join(failed) +
                           '; no pilot, no matched-control training, no seeds 1/2, '
                           'no five-fold, no threshold/word-list/lambda scan.')
        entry = {
            'run_id': run_id,
            'candidate': 'AMTM (Affect-Masked Token Modeling)',
            'task_id': 'RESEARCH_0013',
            'info_source': '6657 unlabeled EmoBank train sentences (three-seed intersection); '
                           'NRC-VAD used only to select mask positions, never as a target',
            'level': 'offline_gate',
            'status': status,
            'exit_code': a.exit_code,
            'ts': ts,
            'command': '/root/autodl-tmp/rankup_project/envs/rankup/bin/python '
                       'scripts/vad_research/amtm_gate0.py --out-dir outputs/amtm/gate0 --device cuda',
            'config_hash': 'sha256:' + prereg_sha,
            'code_hash': 'sha256:' + sha256_file(WORK / 'scripts/vad_research/amtm_gate0.py'),
            'git_commit': (commit or '') + (' (dirty scripts)' if dirty else ''),
            'gpu_seconds': a.gpu_seconds,
            'metrics': metrics,
            'matched_control': 'not trained (Gate 0 is an offline signal audit)',
            'negative_control': 'random-position masking with the same per-sentence mask count',
            'stop_reason': stop_reason,
            'mechanism_reading': (
                'The frozen base.pth (1600 supervised steps) has collapsed token-level identity: '
                'with the same roberta-base LM head, raw roberta-base top-5 is 0.58 and SimCSE '
                'top-5 is 0.15, but base.pth top-5 is 0.00 with near-identical top-5 lists at every '
                'masked position. The masked-affect-token objective is therefore not learnable on '
                'this base, and its lambda=1 gradient is 68.5x the L1 gradient, outside the frozen '
                '[0.01,10] budget. AMTM must be applied to the label-free encoder before the '
                'supervised 1600-step fit, and the token list needs a content-word filter, in a new '
                'pre-registered candidate.'),
            'artifacts': artifacts,
        }
    else:
        run_id = 'R20261106-RESEARCH0013-AMTM-PILOT'
        summary = json.loads((OUT / 'amtm_summary.json').read_text())
        decision = summary['decision']
        status = 'go_candidate' if decision == 'GO_CANDIDATE' else 'no_go'
        metrics = {
            'arms': {arm: {
                'raw': {k: summary['arms'][arm]['raw'][k]
                        for k in ('macro_mae', 'macro_pearson', 'macro_ccc', 'macro_r2')},
                'vrr': {k: summary['arms'][arm]['vrr'][k]
                        for k in ('macro_mae', 'macro_pearson', 'macro_ccc', 'macro_r2')},
                'lambda_u': summary['arms'][arm]['lambda_u'],
                'mask_stats': summary['arms'][arm]['mask_stats'],
            } for arm in ('ctrl', 'amtm', 'rand')},
            'delta_amtm_minus_ctrl': {
                k: summary['delta_amtm_minus_ctrl'][k]
                for k in ('d_mae', 'd_ccc', 'd_r2', 'd_pearson')},
            'delta_amtm_minus_rand': {
                k: summary['delta_amtm_minus_rand'][k]
                for k in ('d_mae', 'd_ccc', 'd_r2', 'd_pearson')},
            'paired_bootstrap': summary['paired_bootstrap'],
            'gate1_checks': summary['gate1_checks'],
            'decision': decision,
            'gate0_sha256': summary['gate0']['sha256'],
        }
        failed = [k for k, v in summary['gate1_checks'].items() if not v]
        stop_reason = None
        if decision != 'GO_CANDIDATE':
            stop_reason = ('Gate 1 failed on ' + ', '.join(failed) +
                           '; no seeds 1/2, no five-fold, no lambda/mask-cap/word-list/lr scan.')
        artifacts = [str(OUT / 'amtm_summary.json'),
                     str(OUT / 'gate1.json'),
                     str(OUT / 'gate0/gate0.json')]
        for arm in ('ctrl', 'amtm', 'rand'):
            artifacts += [str(OUT / f'seed0_fold0/{arm}/oof_predictions.parquet'),
                          str(OUT / f'seed0_fold0/{arm}/amtm_metrics.json'),
                          str(OUT / f'seed0_fold0/{arm}/run_config.json')]
        artifacts += [str(WORK / 'docs/M1_AMTM_PREREG_20261106.md'),
                      str(WORK / 'scripts/vad_research/amtm_gate0.py'),
                      str(WORK / 'scripts/vad_research/train_amtm_fold.py'),
                      str(WORK / 'scripts/vad_research/amtm_summarize.py')]
        entry = {
            'run_id': run_id,
            'candidate': 'AMTM (Affect-Masked Token Modeling)',
            'task_id': 'RESEARCH_0013',
            'info_source': '6657 unlabeled EmoBank train sentences (three-seed intersection); '
                           'NRC-VAD used only to select mask positions, never as a target',
            'level': 'seed0_fold0_pilot',
            'status': status,
            'exit_code': a.exit_code,
            'ts': ts,
            'command': 'python scripts/vad_research/train_amtm_fold.py --fold 0 '
                       '--arm {ctrl,amtm,rand}; python scripts/vad_research/amtm_summarize.py',
            'config_hash': 'sha256:' + prereg_sha,
            'code_hash': 'sha256:' + sha256_file(WORK / 'scripts/vad_research/train_amtm_fold.py'),
            'git_commit': (commit or '') + (' (dirty scripts)' if dirty else ''),
            'gpu_seconds': a.gpu_seconds,
            'metrics': metrics,
            'matched_control': 'ctrl: same base.pth, same 96 steps/lr/optimizer/data order, '
                               'lambda_u=0',
            'negative_control': 'rand: same per-sentence mask count and lambda, random '
                                'non-affect positions',
            'stop_reason': stop_reason,
            'artifacts': artifacts,
        }

    HISTORY.parent.mkdir(parents=True, exist_ok=True)
    existing = []
    if HISTORY.exists():
        existing = [json.loads(x) for x in HISTORY.read_text(encoding='utf-8').splitlines() if x.strip()]
    if any(x.get('run_id') == run_id for x in existing):
        raise SystemExit(f'refusing duplicate run_id: {run_id}')

    lock_path = HISTORY.with_suffix(HISTORY.suffix + '.lock')
    with open(lock_path, 'a+') as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        try:
            with open(HISTORY, 'a', encoding='utf-8') as f:
                f.write(json.dumps(entry, ensure_ascii=False) + '\n')
                f.flush()
                import os
                os.fsync(f.fileno())
        finally:
            fcntl.flock(lk, fcntl.LOCK_UN)

    lines = [x for x in HISTORY.read_text(encoding='utf-8').splitlines() if x.strip()]
    print(json.dumps({
        'run_id': run_id, 'status': status, 'exit_code': a.exit_code,
        'lines_after_append': len(lines),
        'sha256_after_append': sha256_file(HISTORY),
        'stop_reason': entry.get('stop_reason'),
    }, indent=2))


if __name__ == '__main__':
    main()
