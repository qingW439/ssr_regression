# EmoBank continuous VAD regression research archive

This repository holds the frozen first-dataset research code, configurations, technical notes, and metric evidence. The formal first-innovation model is **HDT-M**. MixedEmotions and other second-dataset work is paused.

## Formal scope and current integrity

- Main comparison: Supervised-MLP, AAN, Mean Teacher, RankUp+RDA-UVR, HPL-UVR, SSR-RCUS-UVR, H-S, HDT-M; budgets 250/500/1000, each with 3 seeds × 5 folds.
- Mechanism controls: H-S, H-U, T-HS, HDT-D, HDT-M. P-CE is a separate extension.
- Expected 540 unique formal units; **538 current valid units**. The two missing original units are `supervised_mlp_b250_s0_f0` and `rcus_uvr_b250_s0_f0`.
- `reports/emobank/main_comparison.csv` has 22 currently fully recomputable model×budget rows. `historical_main_24.csv` preserves the original 24-row result without claiming all original assets still exist.

## Entry points

- Research and method notes: `docs/research/`, `docs/emobank/methods/`, `docs/emobank/ablations/`.
- Current and historical metrics: `reports/emobank/`; unit coverage: `experiment_ledger.csv`.
- Asset identities and gaps: `manifests/emobank/` and `reports/emobank/archive_gaps.csv`.
- Code: `src/`; result generation: `tools/archive_emobank.py`; path configuration: `src/wq_paths.py`.
- Environment: `requirements.txt`, `env/requirements-rankup.txt`; execution notes: `docs/research/REPRODUCIBILITY.md`.

Large weights, raw data, teacher caches, and Python environments remain on the research server under `/root/autodl-tmp/rankup_project/01_EmoBank`. The 250-label ablation and extension weights on westb:18174 remain there. Repository manifests refer to them by path and hash; Git does not contain their bytes.

## Branches

- `research/wq-formal`: frozen HDT-M core.
- `research/wq-compare`: this EmoBank comparison and archive.
- `research/wq-dataset2`: paused; no new work.
- Historical branches and existing milestone tags remain intact.

This archive does not launch GPU training. Only the two missing units may later be considered for explicitly labeled recovery retraining. See `docs/research/LIMITATIONS_AND_GAPS.md` for other weight and reproducibility limits.
