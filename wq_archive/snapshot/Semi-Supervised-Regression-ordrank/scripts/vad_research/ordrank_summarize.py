#!/usr/bin/env python3
"""Summarize the ORDRANK seed0/fold0 pilot and apply the frozen Gate 1."""
from __future__ import annotations

import fcntl
import hashlib
import json
import sys
from datetime import datetime, timezone, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path('/root/autodl-tmp/rankup_project')
WORK = ROOT / 'Semi-Supervised-Regression-ordrank'
COMP2 = ROOT / 'Semi-Supervised-Regression-comp2'
HISTORY = COMP2 / 'outputs/auto_search/run_history.jsonl'
sys.path.insert(0, str(COMP2))
from scripts.emobank.train_emobank_supervised import metric_report  # noqa: E402

DIMS = ('V', 'A', 'D')
ARMS = ('ctrl', 'ord', 'shuf')
OUT = WORK / 'outputs/ordrank'
TZ = timezone(timedelta(hours=8))


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def now_iso() -> str:
    return datetime.now(TZ).isoformat(timespec='seconds')


def append_history(entry: dict) -> dict:
    with open(HISTORY, 'a+', encoding='utf-8') as f:
        fcntl.flock(f.fileno(), fcntl.LOCK_EX)
        f.seek(0)
        existing = f.read()
        ids = set()
        for line in existing.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                ids.add(json.loads(line).get('run_id'))
            except Exception:
                pass
        before = len([x for x in existing.splitlines() if x.strip()])
        added = []
        if entry.get('run_id') not in ids:
            f.seek(0, 2)
            f.write(json.dumps(entry, ensure_ascii=False, separators=(',', ':')) + '\n')
            added.append(entry.get('run_id'))
        f.flush()
        f.seek(0)
        after = len([x for x in f.read().splitlines() if x.strip()])
        fcntl.flock(f.fileno(), fcntl.LOCK_UN)
    return {'before': before, 'after': after, 'added': added}


def metrics(y, p):
    m = metric_report(y, p)
    return {
        'macro_mae': float(m['macro_mae_original_scale']),
        'macro_pearson': float(np.mean([m[d]['pearson'] for d in DIMS])),
        'macro_ccc': float(np.mean([m[d]['ccc'] for d in DIMS])),
        'macro_r2': float(np.mean([m[d]['r2'] for d in DIMS])),
        'per_dim': {d: {k: float(m[d][k]) for k in ('mae', 'pearson', 'ccc', 'r2')}
                    for d in DIMS},
        'pred_std': {d: float(p[:, i].std()) for i, d in enumerate(DIMS)},
        'true_std': {d: float(y[:, i].std()) for i, d in enumerate(DIMS)},
        'sd_ratio': {d: float(p[:, i].std() / max(y[:, i].std(), 1e-12))
                     for i, d in enumerate(DIMS)},
        'mean_bias': {d: float((p[:, i] - y[:, i]).mean()) for i, d in enumerate(DIMS)},
    }


def fast(y, p):
    """Vectorized macro MAE / CCC / R2 for bootstrap (original scale)."""
    yt = y * 4.0 + 1.0
    pt = p * 4.0 + 1.0
    mae = np.mean(np.abs(yt - pt))
    cccs, r2s = [], []
    for j in range(3):
        a, b = yt[:, j], pt[:, j]
        am, bm = a.mean(), b.mean()
        av, bv = ((a - am) ** 2).mean(), ((b - bm) ** 2).mean()
        cov = ((a - am) * (b - bm)).mean()
        cccs.append(2.0 * cov / (av + bv + (am - bm) ** 2))
        r2s.append(1.0 - ((a - b) ** 2).sum() / ((a - am) ** 2).sum())
    return float(mae), float(np.mean(cccs)), float(np.mean(r2s))


def main():
    data, base_index = {}, None
    for arm in ARMS:
        d = pd.read_parquet(OUT / f'seed0_fold0/{arm}/oof_predictions.parquet').set_index('id')
        if base_index is None:
            base_index = d.index
        if not d.index.equals(base_index):
            d = d.loc[base_index]
        data[arm] = d
    y = data['ctrl'][[f'y_{k}' for k in DIMS]].to_numpy(np.float64)
    n = len(y)
    preds = {a: data[a][[f'raw_{k}' for k in DIMS]].to_numpy(np.float64) for a in ARMS}
    vpreds = {a: data[a][[f'vrr_{k}' for k in DIMS]].to_numpy(np.float64) for a in ARMS}
    mets = {a: metrics(y, preds[a]) for a in ARMS}
    vmets = {a: metrics(y, vpreds[a]) for a in ARMS}

    rng = np.random.RandomState(20261105)
    idx = rng.randint(0, n, size=(10000, n))
    boot = {}
    for arm in ('ord', 'shuf'):
        dmae, dccc, dr2 = [], [], []
        for b in idx:
            am, ac, ar = fast(y[b], preds[arm][b])
            cm, cc, cr = fast(y[b], preds['ctrl'][b])
            dmae.append(am - cm)
            dccc.append(ac - cc)
            dr2.append(ar - cr)
        boot[arm] = {
            'd_mae': {'mean': float(np.mean(dmae)),
                      'ci95': [float(np.percentile(dmae, 2.5)),
                               float(np.percentile(dmae, 97.5))]},
            'd_ccc': {'mean': float(np.mean(dccc)),
                      'ci95': [float(np.percentile(dccc, 2.5)),
                               float(np.percentile(dccc, 97.5))]},
            'd_r2': {'mean': float(np.mean(dr2)),
                     'ci95': [float(np.percentile(dr2, 2.5)),
                              float(np.percentile(dr2, 97.5))]},
        }

    delta = {}
    for arm in ('ord', 'shuf'):
        delta[arm] = {
            'd_mae': mets[arm]['macro_mae'] - mets['ctrl']['macro_mae'],
            'd_ccc': mets[arm]['macro_ccc'] - mets['ctrl']['macro_ccc'],
            'd_r2': mets[arm]['macro_r2'] - mets['ctrl']['macro_r2'],
            'd_pearson': mets[arm]['macro_pearson'] - mets['ctrl']['macro_pearson'],
            'per_dim_mae_delta': {d: mets[arm]['per_dim'][d]['mae'] -
                                  mets['ctrl']['per_dim'][d]['mae'] for d in DIMS},
            'per_dim_ccc_delta': {d: mets[arm]['per_dim'][d]['ccc'] -
                                  mets['ctrl']['per_dim'][d]['ccc'] for d in DIMS},
            'per_dim_r2': {d: mets[arm]['per_dim'][d]['r2'] for d in DIMS},
            'per_dim_sd_ratio': {d: mets[arm]['sd_ratio'][d] for d in DIMS},
            'per_dim_sd_ratio_delta': {d: mets[arm]['sd_ratio'][d] -
                                       mets['ctrl']['sd_ratio'][d] for d in DIMS},
        }

    specific_mae = delta['ord']['d_mae'] - delta['shuf']['d_mae']
    specific_ccc = delta['ord']['d_ccc'] - delta['shuf']['d_ccc']
    checks = {
        'ord_mae_improve_ge_0.0020': delta['ord']['d_mae'] <= -0.0020,
        'ord_ccc_improve_ge_0.0050': delta['ord']['d_ccc'] >= 0.0050,
        'bootstrap_mae_ci_upper_lt_0': boot['ord']['d_mae']['ci95'][1] < 0.0,
        'bootstrap_ccc_ci_lower_gt_0': boot['ord']['d_ccc']['ci95'][0] > 0.0,
        'no_ord_dim_r2_below_-0.10': all(
            mets['ord']['per_dim'][d]['r2'] >= -0.10 for d in DIMS),
        'sd_ratio_not_lower_by_gt_0.03': all(
            mets['ord']['sd_ratio'][d] >= mets['ctrl']['sd_ratio'][d] - 0.03
            for d in DIMS),
        'ord_specific_vs_shuf': (specific_mae <= -0.0010) or (specific_ccc >= 0.0030),
    }
    decision = 'GO_CANDIDATE' if all(checks.values()) else 'NO-GO'
    gate0 = json.loads((OUT / 'ordrank_gate0.json').read_text())
    summary = {
        'candidate': 'ORDRANK (Zero-shot Ordinal Rank Distillation)',
        'experiment': 'seed0/fold0 bounded pilot: 96-step supervised readout from '
                      'the frozen UVR base, + lambda * dimension-weighted pairwise '
                      'rank loss on frozen zero-shot MLM VAD scores of 6657 '
                      'unlabeled sentences',
        'n_holdout': n,
        'arms': {a: {'raw': mets[a], 'vrr': vmets[a]} for a in ARMS},
        'delta_vs_matched_ctrl': delta,
        'delta_ord_minus_shuf': {
            'd_mae': specific_mae, 'd_ccc': specific_ccc,
            'd_r2': delta['ord']['d_r2'] - delta['shuf']['d_r2'],
        },
        'paired_bootstrap_vs_ctrl': boot,
        'gate1_checks': checks,
        'decision': decision,
        'gate0_key': {k: gate0[k] for k in (
            'spearman_rho', 'abs_spearman', 'true_macro_abs_rho',
            'dimswap_macro_abs_rho', 'active_dims', 'dim_weights', 'tau',
            'top_pair_fraction', 'grad_ratio', 'lambda_for_2pct', 'checks',
            'gate0_pass')},
        'note': 'Student Raw is the primary endpoint. Student Final (VRR) is '
                'reported separately and cannot rescue a Raw failure. No seeds '
                '1/2 and no five-fold were run.',
    }
    sp = OUT / 'ordrank_summary.json'
    sp.write_text(json.dumps(summary, indent=2) + '\n')

    hist = {
        'run_id': 'R20261105-RESEARCH0009-ORDRANK-PILOT',
        'task_id': 'RESEARCH_0009',
        'candidate': summary['candidate'],
        'info_source': 'frozen zero-shot MLM VAD scores (RESEARCH_0007) on 6657 '
                       'unlabeled EmoBank train sentences; pairwise order only; '
                       'no labels in the auxiliary target, no teacher, no DEV/TEST',
        'level': 'seed0_fold0_pilot',
        'status': 'go_candidate' if decision == 'GO_CANDIDATE' else 'no_go',
        'exit_code': 0,
        'ts': now_iso(),
        'command': 'python scripts/vad_research/train_ordrank_fold.py --arm '
                   '{ctrl,ord,shuf} --out-dir outputs/ordrank/seed0_fold0/<arm>; '
                   'python scripts/vad_research/ordrank_summarize.py',
        'config_hash': 'sha256:' + sha256_file(WORK / 'docs/M1_ORDRANK_PREREG_20261105.md'),
        'prereg_sha256': 'sha256:' + sha256_file(WORK / 'docs/M1_ORDRANK_PREREG_20261105.md'),
        'gate0_json_sha256': 'sha256:' + sha256_file(OUT / 'ordrank_gate0.json'),
        'summary_sha256': 'sha256:' + sha256_file(sp),
        'metrics': {
            'raw': {a: mets[a] for a in ARMS},
            'vrr': {a: vmets[a] for a in ARMS},
            'delta_vs_matched_ctrl': delta,
            'delta_ord_minus_shuf': summary['delta_ord_minus_shuf'],
            'paired_bootstrap_vs_ctrl': boot,
            'gate1_checks': checks,
            'gate1_pass': decision == 'GO_CANDIDATE',
            'lambda': {a: json.loads((OUT / f'seed0_fold0/{a}/ordrank_metrics.json').read_text())['lambda'] for a in ARMS},
        },
        'matched_control': 'ctrl: same frozen UVR base.pth, same 96 steps/lr/optimizer/'
                           'data order, lambda_u=0, same dummy unlabeled and rank forward',
        'negative_control': 'shuf: identical weak-score matrix with corpus rows permuted '
                            '(seed 20261105), same loss/weights, independently calibrated',
        'stop_reason': None if decision == 'GO_CANDIDATE' else
                       'Gate 1 failed; see gate1_checks. No seeds 1/2, no five-fold, no scan.',
        'artifacts': [str(sp), str(OUT / 'ordrank_gate0.json')]
                     + [str(OUT / f'seed0_fold0/{a}/oof_predictions.parquet') for a in ARMS]
                     + [str(OUT / f'seed0_fold0/{a}/ordrank_metrics.json') for a in ARMS]
                     + [str(WORK / 'docs/M1_ORDRANK_PREREG_20261105.md'),
                        str(WORK / 'scripts/vad_research/train_ordrank_fold.py'),
                        str(WORK / 'scripts/vad_research/ordrank_gate0.py'),
                        str(WORK / 'scripts/vad_research/ordrank_summarize.py'),
                        str(HISTORY)],
        'dev_read': False,
        'test_read': False,
        'holdout_labels_used': False,
        'gpu_lock': 'Supervisor held /root/autodl-tmp/rankup_project/supervisor_gpu.lock; '
                    'Worker did not acquire it and ran GPU commands directly.',
    }
    h = append_history(hist)
    print(json.dumps({
        'decision': decision,
        'ctrl_raw': mets['ctrl'],
        'ord_raw': mets['ord'],
        'shuf_raw': mets['shuf'],
        'delta': delta,
        'bootstrap': boot,
        'checks': checks,
        'history': h,
    }, indent=2))


if __name__ == '__main__':
    main()
