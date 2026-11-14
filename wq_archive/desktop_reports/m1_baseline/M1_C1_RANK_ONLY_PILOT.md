# M1_C1_RANK_ONLY_PILOT

Phase 3, Tasks 3-4. One seed0 fold0 pilot on the fixed internal **320/80** split.
This is **not** a formal 3-seed OOF result and must not be entered into the baseline table.

## 1. Design

- Outer fold0 train = 400 labeled rows; fixed inner split = **320 train / 80 validation**.
- The outer 100 holdout is not used.
- UVR encoder, 3200 steps, batch 16, LR 1e-5, WD 5e-4, layer decay 0.75.
- No pointwise L1, no 96-step L1 readout.
- Stage 1 score = ARC `logit(class0) - logit(class1)` per V/A/D. The raw score sign is
  identified on the 320 TRAIN rows; isotonic is fit per dimension on the 320 rows and
  evaluated on the 80 rows.
- Arms:
  - **A**: rank-only, labeled pairs only.
  - **B**: rank-only, labeled + unlabeled ARC.
  - **C**: B with shuffled unlabeled pair relations.
- A/B/C use the same initialization, labels, network, optimizer, steps, and calibration.

## 2. Results (80 inner-validation rows)

| Arm | Macro-MAE | CCC | Mid-60% MAE | Tail MAE | V MAE | A MAE | D MAE | Val score Spearman |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A rank-only labeled | 0.18592 | 0.3369 | **0.0820** | 0.3353 | 0.2219 | 0.1784 | 0.1575 | -0.440 |
| B + unlabeled ARC | **0.30903** | 0.3739 | 0.2304 | 0.3398 | 0.3403 | 0.3244 | 0.2623 | -0.418 |
| C shuffled pairs | 0.19819 | 0.1912 | 0.0751 | 0.3785 | 0.2348 | 0.1867 | 0.1730 | -0.332 |

Reference calibrations on the same fold:

| Arm | Macro-MAE | CCC |
|---|---:|---:|
| S + iso | **0.16716** | 0.3740 |
| R + iso | 0.16810 | 0.5083 |
| R_full + iso | 0.16326 | 0.5191 |

## 3. Reading

1. **Rank-only A is worse than every calibrated baseline** (0.1859 vs 0.1633-0.1681).
   Removing L1 and relying on ranking + isotonic does not preserve pointwise accuracy.
2. **Unlabeled ARC B is catastrophically worse** (0.3090). Its validation score standard
   deviation (3.5-3.7) is much larger than its train score standard deviation (~2.0),
   consistent with self-reinforcing pseudo-pair overfitting. This is not a small
   hyperparameter miss.
3. **C's shuffled control has almost no accepted unlabeled pairs** (coverage ~0), so it
   collapses toward A rather than testing a strong shuffled-relation alternative. It is
   still worse than A/isotonic, and no better than the baselines.
4. **Mid-range vs tail:** A's middle error is lower than B's, but its tail error is high;
   B degrades both, so there is no "tail preserved, middle improved" tradeoff. The pilot
   does not support the intended repair.
5. **Rank quality:** train score Spearman ~0.99 but validation ~-0.33 to -0.44 (magnitude
   0.33-0.44), a large generalization gap. Pairwise order learned on 320 labels does not
   transfer strongly enough to the 80 held-out rows.

## 4. Cost

- A/C: about 3-4 min per unit on the RTX 4090; B: about 5-6 min due to the extra weak/
  strong forward and backward passes.
- GPU memory: about 6 GB.
- Calibration: negligible CPU; no extra parameters; score arrays are <1 MB/fold.
- No 96-step readout; no extra pretraining data.

## 5. Decision

`C1_NO_GO`. Rank-only Stage 1 + isotonic is not competitive with S+iso, R+iso, or
R_full+iso; adding the unlabeled ARC makes it substantially worse, so there is no
independent unlabeled gain. The pilot does not justify a 3-seed run.
