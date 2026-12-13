# EmoBank continuous VAD regression research archive

This repository holds the frozen first-dataset research code, configurations, technical notes, and metric evidence. The formal first-innovation model is **HDT-M**. MixedEmotions and other second-dataset work is paused.

## Formal scope and current integrity

- Main comparison: Supervised-MLP, AAN, Mean Teacher, RankUp+RDA-UVR, HPL-UVR, SSR-RCUS-UVR, H-S, HDT-M; budgets 250/500/1000, each with 3 seeds × 5 folds.
- Mechanism controls: H-S, H-U, T-HS, HDT-D, HDT-M; P-CE is a separate initialization extension.
- Expected 570 unique formal units; **570 current valid units** (540 original + 30 new ablation students; 9 T-HS entries are corrected replacements).
- **Current valid results index:** `reports/emobank/CURRENT_RESULTS_INDEX.md`; use repaired T-HS 1000 values (MAE 0.169824, CCC 0.503577), not the historical 0.169592/0.504519. The two previously missing units `supervised_mlp_b250_s0_f0` and `rcus_uvr_b250_s0_f0` were recovered by deterministic retraining on 2026-12-11.
- `reports/emobank/main_comparison.csv` has 24 currently fully recomputable model×budget rows. `historical_main_24.csv` preserves the original 24-row result; `historical_main_27.csv` adds the historical SRV-SLSTM row set. Neither is merged into the formal eight-model table.
- AAN is formally the pairwise word2vec adaptation (`src/external/aan_pairwise.py`), not the RoBERTa `src/baselines/train_aan.py`; see `docs/emobank/methods/aan.md`.

## Research documents

- `docs/research/`: overview, HDT-M method, dataset protocol, UVR initialization, teacher framework, baseline methods, ablation design, experiment protocol, experiment results, reproducibility, asset inventory, limitations.
- `docs/emobank/methods/`: one technical document per formal model.
- `docs/emobank/ablations/`: H-U, T-HS, HDT-D, P-CE and overview.
- `docs/history/train_uvr_v2_3f9355.py`: historical UVR-v2 training source only; not a clean-protocol rebuild recipe.

## Results and manifests

- Current metrics: `reports/emobank/`; unit coverage: `experiment_ledger.csv`; training cost: `training_cost.csv` and `training_cost_shared.csv`.
- Readout: `readout_comparison.csv` (current models only, AAN Base = N/A); historical 250 rows: `historical_readout_250.csv`.
- Asset identities, link repair, cleanup and recovery: `manifests/emobank/` and `reports/emobank/archive_gaps.csv`.
- 2026-12-11 finishing: 105 stale symlinks repointed, 2 missing-unit links removed, 2 obsolete links retired, 0 unexpected broken links; 8 smoke/failed-run files deleted and 40 duplicate point-teacher weights hardlink-deduplicated (~21.8 GiB freed); formal assets untouched.

## Historical-code isolation

Legacy JACF/ARCL/P0/LCRankUp/Sweep scripts, old protocol queues, diagnostic dumps and old-stage documents (1865 tracked historical files) were removed from this formal branch on 2026-12-12. They remain in `archive/wq-compare-20261212`, `archive/wq-history` and the offline bundles; see `docs/history/MOVED_FROM_WQ_M1_20261212.md`.

## Entry points

- Code: `src/`; path configuration: `src/wq_paths.py`; result generation: `tools/archive_emobank.py`; aggregation: `tools/compare_results.py`.
- Environment: `requirements.txt`, `env/requirements-rankup.txt`; execution notes: `docs/research/REPRODUCIBILITY.md`.
- Large weights, raw data, teacher caches and Python environments remain on the research server under `/root/autodl-tmp/rankup_project/01_EmoBank`. The 250-label ablation/extension weights on westb:18174 remain there. Repository manifests refer to them by path and hash; Git does not contain their bytes.

## Branches and tags

- `research/wq-m1`: **single formal first-innovation branch**; EmoBank is frozen here and dataset2 will use this same branch with separate data/config/results.
- `archive/wq-history`: frozen history archive in the main repository worktree.
- `rankup-reproduction`: original-method reproduction branch.
- Existing milestone tags `wq-m1-final-20261210`, `wq-m1-expansion-20261211` are preserved and pushed as existing tags. Final EmoBank archive tag `wq-m1-emobank-final-20261211` points to the frozen EmoBank result. Formal code now lives at `04_Shared/repositories/wq_m1`; `01_EmoBank/code/ssr_compare` is a compatibility symlink.

## Current state

`EMOBANK_COMPLETED_WITH_KNOWN_ARCHIVE_GAPS`. The two missing units were recovered by retraining and no GPU training is running. HPL-UVR 250/500 checkpoints, distribution-teacher per-fold checkpoints, 250 point-teacher weights and the clean-UVR source identity chain remain documented gaps. See `docs/research/LIMITATIONS_AND_GAPS.md`.

Current isolated data and UVR entries are `tools/data/prepare_emobank.py` and `tools/data/train_uvr.py`; the recovered original UVR source is `tools/data/train_uvr_clean.py`. Their CPU `--check` modes were verified without changing formal data or weights. UVR provenance is partial.
