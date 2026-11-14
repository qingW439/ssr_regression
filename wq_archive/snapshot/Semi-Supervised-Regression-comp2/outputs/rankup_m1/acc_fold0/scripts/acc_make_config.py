import hashlib
import json
from pathlib import Path

R = Path('work/m1_failure')
A = R / 'acc'
files = {
    'b2_fold0': A / 'b2_sup_fold0.parquet',
    'b2_fold1': A / 'b2_sup_fold1.parquet',
    'b2_fold2': A / 'b2_sup_fold2.parquet',
    'b2_fold3': A / 'b2_sup_fold3.parquet',
    'b2_fold4': A / 'b2_sup_fold4.parquet',
    'density': A / 'density.csv',
    'gate0': A / 'gate0.json',
    'pilot_metrics': A / 'ACC_pilot_metrics.json',
    'pilot_predictions': A / 'ACC_pilot_predictions.parquet',
    'diagnostics': R / 'ACC_diagnostics.json',
    'gate0_script': R / 'acc_gate0.py',
    'pilot_script': R / 'acc_pilot.py',
    'diag_script': R / 'acc_diag.py',
}
sha = {}
for k, p in files.items():
    sha[k] = hashlib.sha256(p.read_bytes()).hexdigest()

cfg = {
    'task_id': 'RESEARCH_0021',
    'candidate': 'ACC (Atypicality-Conditional Calibration)',
    'level': 'seed0_fold0_pilot',
    'timestamp': '2026-11-11T11:57:00+08:00',
    'base_control': 'B2 UVR-SimCSE supervised, 1600 steps, seed0 fold0, sup_predictions.parquet',
    'calibration_train': 'B2 base OOF predictions of folds 1-4 (400 fold0-training samples); no fold0 holdout labels',
    'density': {
        'encoder': 'frozen pretrained/roberta-base-simcse, mean-pool, L2-normalized',
        'unlabeled_corpus': 'data/emobank_processed/lb500_s0/train_ulb.parquet (7562 texts)',
        'k': 50,
        'statistic': 'mean cosine distance to k nearest unlabeled texts',
        'transform': 'z-score over the 500 labeled texts',
    },
    'calibrator': {
        'form': 'per-dimension OLS: y_d = a_d + b_d*p_d + c_d*z + e_d*(p_d*z)',
        'features': ['intercept', 'p_d', 'z', 'p_d*z'],
        'clip': [0.0, 1.0],
    },
    'thresholds': {
        'delta_mae_leq': -0.0020,
        'delta_pearson_geq': 0.0050,
        'min_per_dim_r2_geq': -0.10,
    },
    'negative_control': 'permute density across texts (100 fixed-seed permutations), refit and re-evaluate',
    'hashes': sha,
}
canonical = json.dumps(cfg, sort_keys=True, separators=(',', ':')).encode()
cfg['config_hash'] = 'sha256:' + hashlib.sha256(canonical).hexdigest()
Path(R / 'ACC_run_config.json').write_text(json.dumps(cfg, indent=2))
print(json.dumps(cfg, indent=2))
