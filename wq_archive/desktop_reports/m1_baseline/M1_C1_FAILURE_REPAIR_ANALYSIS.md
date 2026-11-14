# M1_C1_FAILURE_REPAIR_ANALYSIS

Status: **C1_NO_GO after one targeted repair**
Scope: one seed0 fold0 pilot, fixed 320/80 inner split; no formal 3-seed run.

## 1. What failed

1. **Rank-only A is already worse than calibrated baselines**: 0.18592 vs S+iso
   0.16716, R+iso 0.16810, R_full+iso 0.16326 on the same fold.
2. **Unlabeled ARC B is much worse**: 0.30903; validation score variance is about 3.5-3.7
   vs train score variance about 2.0. This is consistent with self-generated hard
   pseudo-pairs reinforcing the current score and overfitting 320 labels.
3. **C is not a strong shuffled-relation test under the current cutoff**: coverage is
   almost zero, so it collapses toward A. It still does not beat the baselines.
4. **Rank quality does not transfer**: train Spearman about 0.99, validation about -0.33
   to -0.44 (magnitude 0.33-0.44).

## 2. Repair attempted

**Repair 1 - score orientation.** The raw ARC margin was anti-correlated with VAD in all
three dimensions because the training objective identifies order only up to a monotone
transform. The calibration selects the sign on the 320 TRAIN rows before fitting isotonic
regression (all three signs were -1 in this pilot). This is a legitimate re-identification
step, fit without the 80 validation labels. It fixed the constant-prediction collapse and
produced A=0.18592, B=0.30903, C=0.19819.

## 3. Repair not attempted

**Repair 2 - lower unlabeled weight / warmup.** This would only address B. A itself is
already worse than S+iso, R+iso, and R_full+iso; even a perfect B cannot rescue the
rank-only stage if A is 0.019 MAE behind. Reducing the unlabeled weight would not change
the mechanism verdict and would amount to an unprincipled hyperparameter search. It was
not run.

## 4. Why this is enough for NO_GO

The C1 decision requires the unlabeled mechanism to beat its labeled-only twin and a
necessary control, while improving the middle-range pointwise error. Here:

- B > A in MAE by +0.123 (worse), so the unlabeled term has no independent positive gain;
- A > S+iso/R+iso/R_full+iso (worse), so rank-only + isotonic is not competitive;
- C has almost no coverage and no gain;
- B's middle error is 0.2304 vs A 0.0820; no targeted middle repair.

This is a mechanism-level failure, not a single seed fluctuation. The pilot is one fold,
but the effect sizes are large and the failure occurs before any 3-seed expansion; a
formal 3-seed run is not justified.

## 5. Preserved evidence

- Pilot scores/results: `m1_rankonly_pilot.json`, `M1_C1_RANK_ONLY_PILOT.csv`.
- Calibration control: `m1_calibration_control.json`, `M1_C1_CALIBRATION_CONTROL.md`.
- ARC information flow: `M1_C1_ARC_INFORMATION_FLOW.md`.
- Root cause: `M1_ROOT_CAUSE_REPORT.md`.

No formal baseline result was modified or overwritten.
