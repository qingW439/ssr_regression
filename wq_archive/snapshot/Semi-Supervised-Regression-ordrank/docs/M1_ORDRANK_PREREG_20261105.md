# M1 ORDRANK pre-registration (frozen before Gate 0, 2026-11-05)

## 0. Candidate

**ORDRANK**: use the frozen, label-free zero-shot MLM VAD scores (the ZSL
artifact) as a *scale-free pairwise ordering* signal on the 6657 unlabeled
EmoBank training sentences, and add a small dimension-weighted pairwise
logistic ranking term to the matched 96-step pure-supervision readout from the
frozen UVR-SimCSE base.

- Information source: `outputs/zsl/weak_scores.parquet` from RESEARCH_0007.
  These are zero-shot V/A/D scores produced by the local frozen
  `pretrained/roberta-base` MLM with a fixed 24-adjective list and 3 fixed
  cloze templates. They are a function of unlabeled text and an external
  semantic prior only; no EmoBank label, no student/teacher prediction, no
  DEV/TEST. The file is frozen and hashed below, and is read, never rewritten.
- Training signal: for each unlabeled batch, compare regression-head outputs
  on sentence pairs. The target is only the **sign** of the difference of the
  frozen weak scores; no absolute weak level is used. Pairs are restricted to
  the larger half of score gaps within the batch, and dimensions are weighted
  by the squared Gate-0 rank correlation. The loss is a smooth pairwise
  logistic ranking loss on the prediction difference.
- Why this is a new candidate, not a ZSL/LexRank repeat:
  RESEARCH_0007 ZSL passed Gate 0 on this source (V rho 0.724, D rho 0.308)
  but failed Gate 1 because an *absolute-level MSE* to an under-dispersed weak
  target further compressed the already under-dispersed readout (dCCC -0.0216).
  LexRank used a *rank* loss but its NRC-VAD source had signal in only V, so it
  stopped at Gate 0. ORDRANK tests the missing combination: the source that
  already passed the 2-dimension Gate 0, with the signal form that does not
  impose an absolute target scale. It does not change ARC weight, learning
  rate, model, base checkpoint, or supervised budget. It is one pre-registered
  form, not a sweep.

## 1. Frozen protocol (V2 admission, seed0/fold0 pilot)

- Labels: 500 labeled TRAIN for seed0; fold0 manifest
  `outputs/p0/fold_manifest.json`; 400 fit / 100 holdout, each 100-row
  holdout scored only after training. No holdout label enters Gate 0, the
  active-dimension rule, lambda calibration, or training.
- Encoder: frozen UVR-SimCSE `outputs/simcse_e0/seed0_fold0/base.pth`
  (sha256 43db126e1887f1505c42a9637ca5ed002e9591a8ac9e12b0675ae6f0e53eb3b0).
- Readout: existing `RobertaVADRegressor` (768-768-3 MLP), 96 steps, L1 on the
  400 labels, AdamW lr 5e-6, batch 16, weight decay 0.01, grad clip 1.0,
  identical seed, labeled data order, unlabeled data order and dropout stream
  across arms.
- Unlabeled corpus: the 6657 ids in the intersection of the three seeds'
  `train_ulb.parquet`; no holdout text. Corpus hash is reported.
- Matched pure-supervision control (`ctrl`): lambda_u = 0, but the same
  unlabeled forward and the same ranking-loss computation are executed so that
  dropout RNG and compute match the candidate exactly.
- Negative control (`shuf`): identical frozen weak-score matrix with rows
  permuted across the 6657 unlabeled sentences (seed 20261105); same active
  dimensions, weights, loss form, independently calibrated to the same 2%
  gradient budget, same 96 steps/data order/compute.

## 2. Ranking signal (fixed before Gate 0)

For active dimension d, let s_i be the frozen weak score of unlabeled sentence
i and p_i the current regression-head output. For every off-diagonal pair
(i, j) in a batch:

  delta_s = s_i - s_j,  delta_p = p_i - p_j
  loss_pair = softplus(-sign(delta_s) * delta_p / tau)

with tau = 0.05 in normalized VAD units. Pairs are restricted to the larger
half of |delta_s| in that batch and dimension (top 50%, threshold = the 50th
percentile of off-diagonal |delta_s|; ties included), so noisy near-ties carry
no weight. The batch loss is the mean over selected pairs, averaged over
active dimensions with weights

  w_d = max(rho_d, 0)^2 / sum_{d' active} max(rho_d', 0)^2,

where rho_d is the Gate-0 Spearman correlation on the 400 training labels.
Active dimensions are exactly those with |rho_d| >= 0.30. `shuf` uses the same
matrix rows permuted; its weights and active dimensions are unchanged.

The auxiliary term is `lambda * L_rank`. `lambda` is calibrated once at step 0
on fixed matched batches (16 labeled rows, 16 unlabeled rows) so that the
ranking-loss gradient norm is 2% of the supervised L1 gradient norm at
lambda = 1, then frozen for all 96 steps. No lambda, tau, pair fraction,
dimension subset or weight scan after any result.

## 3. Gate 0 (offline, train-400 only; stop before GPU training if any check fails)

G1. Rank signal: |Spearman rho| >= 0.30 against the 400 training-fold labels
    in at least 2 of 3 dimensions.

G2. Specificity: real macro |rho| >= 0.30 and real macro |rho| minus the
    dimension-swapped macro |rho| >= 0.05. The swap maps V<-A words, A<-D
    words, D<-V words, as frozen in RESEARCH_0007.

G3. Optimisation budget: at lambda = 1 the ranking-loss gradient norm divided
    by the supervised L1 gradient norm is in [0.01, 10] on the fixed
    calibration batches.

G4. Non-degeneracy: for every active dimension, fewer than 50% of off-diagonal
    pairs in the calibration batch are tied (|delta_s| < 1e-9).

Any failure: `NO-GO` at Gate 0, no GPU training, no seeds 1/2, no five-fold,
no alternative source, loss, tau, margin, pair fraction or dimension subset.

## 4. Gate 1 (bounded seed0/fold0 pilot; stop after this fold)

Only if Gate 0 passes, train `ctrl`, `ord`, `shuf` once each (96 steps) and
evaluate Student Raw on the 100 holdout rows. `ord` must satisfy all of:

1. Delta Macro-MAE vs `ctrl` <= -0.0020.
2. Delta Macro-CCC vs `ctrl` >= +0.0050.
3. Paired bootstrap (10,000 resamples of the 100 holdout rows, seed 20261105):
   dMAE 95% CI upper < 0 and dCCC 95% CI lower > 0.
4. No dimension has OOF R2 < -0.10.
5. SD ratio is not lower than ctrl by more than 0.03 in any dimension
   (explicit test of the ZSL compression failure mode).
6. Specificity: ord beats `shuf` by dMAE <= -0.0010 or dCCC >= +0.0030.

If any condition fails: `NO-GO`, no seeds 1/2, no five-fold, no scan. Student
Final (existing VRR post-processing) is reported for completeness but cannot
rescue a Student Raw failure. A GO is only a candidate for the independent
three-seed V2 gate; it is not an M1 claim.

## 5. Outputs and integrity

- Worktree: `/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-ordrank`
  (new branch `m1/ordrank` from 8cd2a34; no historical model or baseline
  overwritten).
- Outputs: `outputs/ordrank/ordrank_gate0.json`,
  `outputs/ordrank/seed0_fold0/{ctrl,ord,shuf}/{oof_predictions.parquet,ordrank_metrics.json}`,
  `outputs/ordrank/ordrank_summary.json`, logs under `outputs/ordrank/logs/`.
- Every gate/pilot run appends one JSON line to
  `/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-comp2/outputs/auto_search/run_history.jsonl`
  with id, timestamp, command/config hash, status, exit code, metrics and
  artifact paths.
- The Supervisor holds `/root/autodl-tmp/rankup_project/supervisor_gpu.lock`;
  this worker does not re-acquire it and runs GPU commands directly.
- No model checkpoint is written. No DEV/TEST file is opened.

## 6. Frozen hashes

- Pre-registration: this file's sha256 is recorded in every gate/pilot JSON.
- Frozen weak scores:
  `4587ab47169588eeda3e89c1bb052ab91865e5aada48669d24bd2bd718e9fcf6`.
- Base checkpoint:
  `43db126e1887f1505c42a9637ca5ed002e9591a8ac9e12b0675ae6f0e53eb3b0`.
- Fold manifest:
  `83ced6c60813c729c42d84396ef843ac2cd9ee288336c2c1869e457a733e4311`.

## 7. Known limitations stated before the result

- Only V and D are expected to be active; A is expected to be inactive
  (ZSL A rho 0.068). A macro gain therefore has to come from about two thirds
  of the metric and is diluted by an unchanged A dimension.
- The ranking signal is local to a batch (16 sentences) and constrains order,
  not absolute level; a null result would close this loss form for this source,
  not all ordinal semi-supervised methods.
- The pilot uses 100 holdout rows and cannot resolve 0.002 MAE by itself; the
  decision relies on the paired bootstrap and the direction of all three macro
  metrics.
