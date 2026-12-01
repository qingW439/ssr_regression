# EmoBank Protocol v2 — README

This directory is the frozen data protocol for all future M1/M2 experiments.

## Source

- Repository: https://github.com/JULIELab/EmoBank
- Commit: `248ce2a43e165a66d31aeaed83cff9641d6654e0`
- Corpus file: `corpus/emobank.csv`
- SHA256: `6d9dead0323aba602f8e4dc3d23930dbcf81810005299abcfac1480e9fa6450f`
- Official counts: train 8062 / dev 1000 / test 1000.
- TEST is never read or parsed by any script in this protocol.

## Cleaning rules (fixed before model results)

1. Only the official TRAIN rows are used to build roles.
2. Texts are grouped by normalized text: NFKC, zero-width removal, whitespace collapse, casefold.
3. The 71 normalized-text groups with conflicting V/A/D labels are removed from both roles.
4. The 13 additional groups whose text also occurs in DEV are removed from both roles
   (DEV labels are never read; only id/text is used for this isolation check).
5. 6000 groups are sampled once with NumPy `default_rng(20261201)` and frozen as the common
   unlabeled pool; output is sorted by ID and contains only `id,text`.
6. The remaining 1866 groups form the labeled candidate pool. Per seed, a fixed permutation
   (`default_rng(20261201+seed)`) gives a nested order: first 250 ⊂ first 500 ⊂ first 1000.
7. No model result, DEV metric, or hyperparameter was used to choose any sample.

## Counts

| item | n |
| --- | --- |
| official TRAIN rows | 8062 |
| unique normalized texts | 7950 |
| conflicting-label groups removed | 71 (183 rows) |
| extra DEV-text groups removed | 13 |
| eligible groups | 7866 |
| frozen unlabeled pool | 6000 |
| labeled candidate pool | 1866 |

## Files

- `DATASET_MANIFEST.json` — counts, seeds, fold hashes, file hashes, unlabeled ID hash.
- `CLEANING_REPORT.json` — cleaning counts/rules.
- `DUPLICATE_GROUPS.json` — all duplicate text groups with IDs and label variants.
- `unlabeled_pool.parquet` — **id,text only**, 6000 rows, frozen order.
- `unlabeled_ids.npy` — frozen order used by all models.
- `labeled_candidate_manifest.json` — candidate IDs/hashes, **no labels**.
- `private/candidate_labels.parquet` — benchmark-only labels; training code must never read it.
- `labeled/lb{budget}_s{seed}.parquet` — selected nested labels (250/500/1000).
- `folds/b{budget}_s{seed}/fold_manifest.json` and `B_s{seed}_f{fold}/split.json` — outer 5-fold
  and 4-group teacher cross-fit splits.
- `HASHES.json` — SHA256 of every protocol asset.
- `audit/` — raw/legacy/UVR audit evidence (excluded from the protocol hash set).
- `ACCEPTANCE_TESTS.json` — 15 real-file checks.

## Usage

```python
from budget_protocol import BudgetProtocol
p = BudgetProtocol(budget=250, seed=0, fold=1, protocol='v2')  # default in training entries
tr, ho = p.student_unit()
tr_t, ho_t, _ = p.teacher_unit(0)
u_ids, u_texts = p.load_unlabeled()
```

Every training entry (`train_teacher_hist.py`, `train_hdt.py`, `train_hist.py`,
`pretrain_vad_repr.py`, `make_fused_fold.py`, `train_rankup3d_oof.py`) accepts
`--protocol v2` (default v2) and resolves paths through the same resolver.
The v2 output namespace is `m1_v2_final/`.

## Forbidden

- Do not reuse the legacy 6657/7812/7562/7062 pools for v2.
- Do not reuse the legacy `roberta-base-simcse` checkpoint: its corpus overlaps DEV/eval text
  and contains 442–448 labeled IDs at 1000 labels.
- Do not read `test_gold.parquet` or TEST rows.
- Do not read `private/candidate_labels.parquet` from training code.
