# M1 candidate pre-registration: FTR (Frozen Two-stage Residual)

> Written and frozen **before** any FTR training or evaluation. sha256 is recorded in
> every run. Thresholds below are not changed after seeing results.
> Task: RESEARCH_0011. Date: 2026-11-06 (Asia/Shanghai).

## 0. One-line hypothesis

A 21-dimensional **label-free zero-shot affect profile** of a sentence carries linear
information that the matched 96-step supervised readout does not expose; adding it as a
**closed-form ridge residual fitted only on the 400 training labels**, with the encoder and
readout **frozen**, yields an OOF Macro-MAE improvement of at least 0.0020 (1-5 scale) and a
Macro-CCC improvement of at least 0.0050 over the matched pure-supervision control.

## 1. Why this is a new candidate, not a ZSPA repair

RESEARCH_0010 (ZSPA) injected the same source through a **zero-initialised side branch
trained jointly** with the encoder. Its Gate 0 passed (ridge on the label-free SimCSE feature:
dMAE -0.00415, dCCC +0.04472 vs base), but the joint 96-step optimisation *degraded* the
readout (dMAE +0.00259, dCCC -0.00993) and raised the training L1. The ZSPA report explicitly
lists a "frozen closed-form residual" as a **new candidate with its own pre-registration**.

FTR changes the **training signal**, not the source: the encoder/readout receive no auxiliary
gradient at all. The side information can only enter through a 21x3 linear map fitted in closed
form on the 400 training labels, so it cannot perturb the representation-learning trajectory.

## 2. Data, labels and isolation

- Outer protocol: EmoBank lb500, seed 0, outer fold 0 of `outputs/p0/fold_manifest.json`
  (400 train / 100 fold-out). Only the 400 labels of this fold are used to fit anything.
- The 100 fold-out labels are used **only** to compute the final OOF metrics after all
  predictions are frozen. They are never used in training, alpha selection, arm construction
  or early stopping.
- DEV and official TEST are not read.
- Side features: the frozen 21-d zero-shot profile computed by RESEARCH_0010
  (`outputs/zspa_fix1/side_features.parquet`, column-z-scored, PCA-12 whitened + 9 pole
  aggregates). These features are label-free; their construction used the 7562/6657 unlabeled
  train sentences and the sentence text only. No VAD label entered their construction.
- Base readout: `Semi-Supervised-Regression-comp2/outputs/simcse_e0/seed0_fold0/base.pth`
  (UVR-SimCSE 1600-step base, sha256 recorded), then the **matched 96-step pure-supervision
  readout** (L1, AdamW lr 5e-6, wd 0.01, bs 16, clip 1.0, seed/order fixed), exactly the
  ZSPA ctrl recipe (RESEARCH_0010 ctrl raw Macro-MAE 0.150793, CCC 0.482822).

## 3. Candidate / control / negative control

| arm | construction |
|---|---|
| `none` | matched pure-supervision control: 96-step readout, prediction = base output, residual = 0 |
| `ftr` | prediction = base output + ridge residual fitted on the 21-d side vector, target = y - cross-fitted base output |
| `shuf` | identical pipeline with the side matrix rows permuted within the 400 train rows and, independently, within the 100 holdout rows (seed 20261105) |

The three arms share the **same trained base readout** (one training run) because the residual
is closed-form and does not change the network. This removes optimiser/seed noise from the
comparison; `shuf` matches capacity, compute and label use exactly.

### 3.1 Cross-fitted residual (no label leakage into the outer holdout)

1. Split the 400 outer-train rows into 5 inner folds (fixed permutation, seed 20261105).
2. For each inner fold train the same 96-step readout on 320 rows and predict the held 80.
   This yields **out-of-fold base predictions for all 400 training rows**.
3. Residual target `r = y_train - oof_base_pred`.
4. Ridge `r ~ side` (21 features, unpenalised intercept; column mean/std fitted on the ridge
   training part only). Alpha is chosen by 5-fold CV **inside the 400** over the fixed grid
   `{0.1, 1, 10, 100, 1000}`; ties go to the larger alpha.
5. Refit on all 400 with the chosen alpha and add the residual to the outer model's 100
   holdout predictions. No holdout label is touched.

This is the only hyper-parameter selection, and it is inside the 400 labels, as required by
`ADMISSION_V2_PREREGISTERED.md` §2.

## 4. Decision rule (frozen)

Scale: 1-5 (metrics reported by `metric_report`, MAE multiplied by 4 as in the project
convention). Decision basis: **Student Final** = base + residual, 100 outer holdout rows.

Primary (both required):

- P1 `ftr - none` Macro-MAE <= **-0.0020**
- P2 `ftr - none` Macro-CCC >= **+0.0050**

Specificity (required):

- P3 `ftr - shuf`: Macro-MAE <= **-0.0010** OR Macro-CCC >= **+0.0030**

Non-degeneracy (required):

- P4 no dimension has Student-Final R^2 < **-0.10**;
- P5 no dimension has SD-ratio lower than the control's by more than **0.03**.

Student Raw (base only) is reported for both arms but is **not** a decision basis; it cannot
be used to claim a training-side gain. Paired bootstrap over the 100 holdout rows (B=10000)
is reported for information only and is not gated at n=100 (the V2 three-seed gate later owns
that).

Any of P1-P5 failing => **NO-GO**; no seeds 1/2, no five-fold, no alpha/k/PCA/side-lr scan,
no architecture change. All passing => **GO_CANDIDATE** only, explicitly not a V2 GO; it must
then face the independent three-seed V2 gate.

## 5. Reporting / discipline

- Report Macro and per-dimension (V/A/D) MAE, Pearson, CCC, R^2, SD ratio, mean bias.
- Report Student Raw and Student Final for all three arms.
- New worktree/branch only; no historical model, prediction or baseline is overwritten.
- Every run appends one JSON line to
  `/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-comp2/outputs/auto_search/run_history.jsonl`
  with id, timestamp, command/config hash, status, exit code, metrics and artifact paths.
- Supervisor holds `supervisor_gpu.lock`; the Worker does not re-acquire it and runs GPU
  commands directly.
