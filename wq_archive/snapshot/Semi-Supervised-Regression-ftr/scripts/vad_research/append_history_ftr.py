#!/usr/bin/env python3
"""Append RESEARCH_0011 FTR records to the shared run_history.jsonl (append only)."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path('/root/autodl-tmp/rankup_project')
HIST = ROOT / 'Semi-Supervised-Regression-comp2/outputs/auto_search/run_history.jsonl'
WORK = ROOT / 'Semi-Supervised-Regression-ftr'


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out-dir', type=Path, required=True)
    ap.add_argument('--exit-code', type=int, required=True)
    ap.add_argument('--gpu-seconds', type=float, default=None)
    a = ap.parse_args()
    out = a.out_dir.resolve()
    pay = json.loads((out / 'history_payload.json').read_text())
    m = pay['metrics']
    ts = datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds')
    artifacts = [
        str(out / 'ftr_metrics.json'),
        str(out / 'oof_predictions.parquet'),
        str(out / 'run_config.json'),
        str(out / 'label_isolation.json'),
        str(out / 'history_payload.json'),
        str(WORK / 'docs/M1_FTR_PREREG_20261105.md'),
        str(WORK / 'docs/M1_FTR_RESULT_20261105.md'),
        str(WORK / 'scripts/vad_research/train_ftr_fold.py'),
        str(WORK / 'scripts/vad_research/append_history_ftr.py'),
        str(WORK / 'outputs/ftr/logs/ftr_pilot.log'),
        str(HIST),
    ]
    recs = [
        {
            'run_id': 'R20261106-RESEARCH0011-FTR-PILOT',
            'task_id': 'RESEARCH_0011',
            'candidate': 'FTR (Frozen Two-stage Residual)',
            'info_source': ('21-d label-free zero-shot affect profile (24 adjectives x 3 templates, '
                            'roberta-base MLM, PCA-12 whitened + 9 pole aggregates; fit on the '
                            'unlabeled corpus only); no VAD labels, no pseudo-labels, no teacher, '
                            'no DEV/TEST'),
            'level': 'seed0_fold0_pilot',
            'status': 'go_candidate' if pay['gate1_decision'] == 'GO_CANDIDATE' else 'no_go',
            'gate1_decision': pay['gate1_decision'],
            'exit_code': a.exit_code,
            'ts': ts,
            'command': ('python scripts/vad_research/train_ftr_fold.py --fold 0 '
                        '--side-features <zspa_fix1>/side_features.parquet '
                        '--out-dir outputs/ftr/seed0_fold0'),
            'config_hash': 'sha256:' + pay['config_hash'],
            'prereg_sha256': 'sha256:' + pay['prereg_sha256'],
            'script_sha256': 'sha256:' + pay['script_sha256'],
            'code_hash': 'sha256:' + pay['script_sha256'],
            'git_commit': '8cd2a34 (worktree m1/ftr, new branch; prereg/scripts uncommitted but hashed)',
            'gpu_seconds': a.gpu_seconds,
            'metrics': m,
            'matched_control': ('none: exact same 96-step readout from the same base.pth; residual=0; '
                                'same 400 labels, same inner folds'),
            'negative_control': ('shuf: identical side matrix with rows permuted within the 400 train '
                                 'rows and within the 100 holdout rows (seed 20261105), same ridge, '
                                 'same alpha grid and label budget'),
            'stop_reason': (None if pay['gate1_decision'] == 'GO_CANDIDATE' else
                            'Gate 1 failed on the frozen FTR criteria; no seeds 1/2, no five-fold, '
                            'no alpha/k/PCA/side-lr scan.'),
            'artifacts': artifacts,
            'dev_read': False,
            'test_read': False,
            'holdout_labels_used_in_training_or_fitting': False,
            'gpu_lock': ('Supervisor held /root/autodl-tmp/rankup_project/supervisor_gpu.lock; '
                         'the Worker did not acquire or wrap GPU commands in flock.'),
        }
    ]
    existing = set()
    if HIST.exists():
        for line in HIST.read_text().splitlines():
            if not line.strip():
                continue
            try:
                existing.add(json.loads(line).get('run_id'))
            except Exception:
                pass
    for r in recs:
        if r['run_id'] in existing:
            print('SKIP existing', r['run_id'])
            continue
        with open(HIST, 'a') as f:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
            f.flush()
            os.fsync(f.fileno())
        print('APPENDED', r['run_id'], 'bytes_now', HIST.stat().st_size)
    if HIST.exists():
        print('history_sha256', sha(HIST), 'lines',
              len(HIST.read_text().splitlines()))


if __name__ == '__main__':
    main()
