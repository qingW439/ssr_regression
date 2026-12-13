# HDT-M final ablation and 570-unit registry (2026-12-13)

## Completion

- 54/54 fixed training units completed on one RTX 4090.
- 9 T-HS 1000-label repair students.
- 15 HDT-M without-correction students.
- 15 full-outer single teachers.
- 15 single-teacher HDT-M students.
- 39 student units and 15 teacher units; zero failed/incomplete units.
- Original 540-unit records preserved as `*_540_frozen.csv`.
- Current formal student ledger: **570 unique units** (540 + 30 new; 9 T-HS entries replaced by repaired versions, not counted twice).

## Table 1 — core mechanism ablation (500 labels)

| Model | A | B | C | Macro-MAE | Macro-CCC |
|---|---|---|---|---|---|
| H-S | × | × | × | 0.171400 | 0.478308 |
| HDT-D | ✓ | × | × | 0.168553 | 0.477069 |
| HDT-M w/o Correction | ✓ | ✓ | × | 0.168146 | 0.476824 |
| HDT-M Full | ✓ | ✓ | ✓ | 0.168127 | 0.476704 |

The without-correction target differs from the corrected target by only about 1.4e-6 at maximum; the two trained variants differ by about 1.9e-5 Macro-MAE. Under the current 500-label, three-seed setting the results are very close and no clear independent correction benefit was observed. This is not a formal statistical equivalence test.

## Table 2 — teacher fusion strategy (500 labels)

| Model | Teachers | Macro-MAE | Macro-CCC |
|---|---:|---:|---:|
| HDT-M Single Teacher | 1 | 0.170526 | 0.484630 |
| HDT-M Multi-Teacher | 4 | 0.168127 | 0.476704 |

The four-teacher ensemble has lower MAE but lower CCC than the full-outer single teacher. It is not uniformly better; this is an ensemble-strategy comparison, not an equal-compute teacher-count causal estimate.

## Table 3 — mechanism replacement (500 labels)

| Model | Macro-MAE | Macro-CCC |
|---|---:|---:|
| Supervised-MLP | 0.175637 | 0.428564 |
| H-S | 0.171400 | 0.478308 |
| H-U | 0.169474 | 0.441946 |
| T-HS | 0.168995 | 0.471142 |
| HDT-D | 0.168553 | 0.477069 |
| HDT-M | 0.168127 | 0.476704 |

## Table 4 — 1000-label T-HS repair

| Version | Macro-MAE | Macro-CCC |
|---|---:|---:|
| Before repair | 0.169592 | 0.504519 |
| After repair | 0.169824 | 0.503577 |

Only the 9 affected T-HS folds were retrained; the other 6 folds were retained. The repair was for target correctness, not for improving the metric. Per-seed and paired-unit tables are in `t_hs_1000_repair.csv` and `t_hs_1000_paired_units.csv`.

## Files

- `core.csv`, `fusion.csv`, `replacement.csv`: macro/V/A/D mean±sample-SD and status.
- `per_seed.csv`: each seed's five-fold merged OOF metrics.
- `paired_seed_differences.csv`: paired seed differences.
- `t_hs_1000_repair.csv`, `t_hs_1000_paired_units.csv`: T-HS before/after.

Evaluation merges five OOF folds per seed first, then computes metrics, then summarizes three seeds. It does not average 15 correlated fold metrics or treat them as independent samples.
