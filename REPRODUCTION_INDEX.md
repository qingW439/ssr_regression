# RankUp reproduction index (frozen 2026-12-12)

## Scope

This branch is the independent reproduction of the official RankUp family:

- Paper: *RankUp: Boosting Semi-Supervised Regression with an Auxiliary Ranking Classifier*, NeurIPS 2024.
- Official repository: https://github.com/pm25/semi-supervised-regression
- Frozen reproduction code commit: `b5b1747`.
- Reproduction index introduced at: `8d07c23`.
- Dataset: Yelp Review, 250 labels; 3 seeds (0,1,2).
- Algorithms: supervised, RankUp, RankUp+RDA.
- This is **not** the EmoBank task-adaptation comparison and not a claim of HPL/SSR-RCUS original-method reproduction.

## Real records

| Method | Seeds | Test MAE mean ± sd | R² mean ± sd | SRCC mean ± sd | Verification |
|---|---:|---:|---:|---:|---|
| supervised | 3 | 0.725241 ± 0.031435 | 0.541675 ± 0.030274 | 0.746795 ± 0.010819 | PASS |
| rankup | 3 | 0.658027 ± 0.020400 | 0.648823 ± 0.014557 | 0.830371 ± 0.002248 | PASS |
| rankuprda | 3 | 0.630932 ± 0.013490 | 0.653262 ± 0.015731 | 0.811961 ± 0.007276 | PASS |

Source: `repro_records/yelp250/test_metrics_summary.csv` and `test_metrics_by_seed.csv`.

## Files

- `config/nlp/` — official Yelp 250 configs for the reproduced methods.
- `repro_records/yelp250/` — per-seed metrics, config hashes, checkpoint hashes, pip freeze, README.
- `repro_records/branch_assets/weights.jsonl` — weight index; weights are not stored in Git.
- `results/*_average_log.csv` — upstream benchmark logs; not new EmoBank results.
- `train.py`, `eval.py`, `semilearn/`, `scripts/` — official RankUp code.

## Non-claims

- No original HPL or SSR-RCUS independent reproduction is present.
- No EmoBank 540-unit formal result belongs to this branch.
- No training/retraining was performed for this index.
