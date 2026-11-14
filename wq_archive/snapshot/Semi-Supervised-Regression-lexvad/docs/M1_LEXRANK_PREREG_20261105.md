# M1 LexRank pre-registration (frozen before Gate 0 metrics, 2026-11-05)

## 0. Candidate

**LexRank**: use an external, human-rated word-level VAD lexicon (NRC-VAD v2
English) to induce a scale-free pairwise ordering signal on the 6657 unlabeled
EmoBank training sentences, and add it as a small auxiliary ranking term to the
matched 96-step pure-supervision readout from the frozen UVR-SimCSE base.

- Information source: NRC-VAD v2 English valence/arousal/dominance word norms
  (20,007 entries per dimension, downloaded from the `shifterator` 0.3.0 wheel
  and extracted on the host), applied to the text of the 6657 unlabeled train
  sentences (intersection of `lb500_s0/s1/s2` `train_ulb`). The lexicon is an
  external human prior: it is not fitted on EmoBank labels, not a PMI-induced
  lexicon (LAWS), not an MLM zero-shot score (ZSL), not a student/teacher
  pseudo-label (P0/JACF/ACLDP/RankUp), not document order (ASC/CxT), and not a
  feature/output smoothing term (FGRC/VAT/LRC).
- Training signal: pairwise margin ranking loss on the regression head's
  predictions for unlabeled sentences, with the ordering target given by the
  NRC-VAD sentence score. The loss is scale-free (it constrains order, not
  absolute level), which directly avoids the under-dispersed absolute-level MSE
  failure of ZSL and the variance compression it caused.
- Active dimensions: a dimension is used only if its lexicon score has
  |Spearman rho| >= 0.30 against the 400 training-fold labels in Gate 0. This is
  a train-fold-only, pre-registered rule; the holdout labels are not used.
- lambda: calibrated once at step 0 on fixed matched batches so that the
  ranking-loss gradient norm is 2% of the supervised L1 gradient norm at
  lambda=1; then frozen for all 96 steps. No lambda, margin, temperature or
  active-dimension scan after any result.

## 1. Why this is a new candidate, not a RankUp/ZSL repeat

RankUp-3D/ARC learns pairwise *class probabilities* from model-generated
weak/strong pseudo-labels; ZSL distils *absolute* MLM weak scores with MSE.
LexRank takes the pairwise target from an *external human VAD lexicon* and uses
a *margin ranking loss on the regression output*, with no pseudo-label and no
absolute-level target. The failure mode of RankUp (MAE weak, fold1 direction
flip) and of ZSL (MSE shrinks an already variance-compressed readout) are both
addressed by construction: the term is scale-free and is capped at a 2% gradient
budget. This candidate is bounded to one form; it is not a sweep.

## 2. Protocol (V2 admission, seed0/fold0 pilot)

- Labels: 500 labeled TRAIN for seed0; fold0 manifest `outputs/p0/fold_manifest.json`;
  400 train / 100 holdout. Only the 400 train labels enter fitting, Gate 0 or
  lambda calibration. Holdout labels are used only to score the OOF predictions
  after training.
- Encoder: frozen UVR-SimCSE `outputs/simcse_e0/seed0_fold0/base.pth`
  (sha256 43db126e1887f1505c42a9637ca5ed002e9591a8ac9e12b0675ae6f0e53eb3b0).
- Readout: the existing `RobertaVADRegressor` (768-768-3 MLP), 96 steps, L1,
  AdamW lr 5e-6, batch 16, weight decay 0.01, grad clip 1.0, identical seed,
  data order and dropout stream across arms.
- Matched pure-supervision control (`ctrl`): lambda_u=0, but the same unlabeled
  forward and ranking-loss computation are executed so the dropout RNG and
  compute match the candidate exactly.
- Negative control (`shuf`): identical lexicon score matrix with rows permuted
  across unlabeled sentences (seed 20261105), same loss form, independently
  calibrated to the same 2% gradient budget, same 96 steps/data order/compute.
- No DEV/TEST access. No holdout text in the unlabeled corpus.

## 3. Gate 0 (offline, train-400 only; stop before GPU if any check fails)

G1. Lexicon coverage: >= 0.60 of sentences have at least one matched token, and
    mean token coverage >= 0.50.

G2. Lexicon signal: |Spearman rho| >= 0.30 against the 400 training-fold labels
    in at least 2 of 3 dimensions.

G3. Incremental value over the frozen representation: in 5-fold cross-validation
    *inside the 400 training labels*, a ridge on [frozen UVR feature, lexicon
    features] must improve OOF Macro-MAE by >= 0.0015 and Macro-CCC by >= 0.0030
    over the same ridge on the frozen UVR feature alone. `real` must also beat
    the row-permuted-lexicon ridge by >= 0.0010 MAE or >= 0.0020 CCC.

G4. Optimisation budget: at lambda=1 the ranking-loss gradient norm / supervised
    L1 gradient norm must be in [0.01, 10] on the fixed calibration batches.

Any failure: `NO-GO` at Gate 0, no GPU training, no seeds/folds, no alternative
lexicon, margin, temperature, dimension subset or lambda tried.

## 4. Gate 1 (bounded seed0/fold0 pilot; stop after this fold)

Only if Gate 0 passes, train `ctrl`, `lex`, `shuf` once each (96 steps) and
evaluate Student Raw on the 100 holdout rows. `lex` must satisfy all of:

1. Delta Macro-MAE vs `ctrl` <= -0.0020.
2. Delta Macro-CCC vs `ctrl` >= +0.0050.
3. Paired bootstrap (10,000 resamples, seed 20261105): dMAE 95% CI upper < 0 and
   dCCC 95% CI lower > 0.
4. No dimension has OOF R2 < -0.10.
5. SD ratio is not lower than ctrl by more than 0.03 in any dimension.
6. Specificity: lex beats `shuf` by dMAE <= -0.0010 or dCCC >= +0.0030.

If any condition fails: `NO-GO`, no seeds 1/2, no five-fold, no scan. Student
Final (existing VRR post-processing) is reported for completeness but cannot
rescue a Student Raw failure.

## 5. Outputs and integrity

- Worktree: `/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-lexvad`
  (new branch `m1/lexvad` from 8cd2a34; no historical model or baseline
  overwritten).
- Outputs: `outputs/lexvad/lexvad_gate0.json`, `outputs/lexvad/weak_scores.parquet`,
  `outputs/lexvad/seed0_fold0/{ctrl,lex,shuf}/{oof_predictions.parquet,lexvad_metrics.json}`,
  `outputs/lexvad/lexvad_summary.json`, logs under `outputs/lexvad/logs/`.
- Every gate/pilot run appends one JSON line to
  `/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-comp2/outputs/auto_search/run_history.jsonl`
  with id, timestamp, command/config hash, status, exit code, metrics and
  artifact paths.
- The Supervisor holds `/root/autodl-tmp/rankup_project/supervisor_gpu.lock`;
  this worker does not re-acquire it and runs GPU commands directly.

## 6. Frozen hashes

- Pre-registration: this file's sha256 is recorded in every gate/pilot JSON.
- Lexicon files: valence 87cbe36f625255dbcd029424ee60fd8b15e9e25803ea261a00831f377656b797,
  arousal 81bc172685e0fa220c3a0f48732c6dd0efdd80ed850af17ceeff9d3bbb8bb0c1,
  dominance 15bc47e784453192548986f859e0dcbd983e41e683f644c66ff612875713f09a.
- Base checkpoint: 43db126e1887f1505c42a9637ca5ed002e9591a8ac9e12b0675ae6f0e53eb3b0.

## 7. Known limitations stated before the result

- NRC-VAD is word-level; sentence scores ignore negation, sarcasm and context.
  Coverage and specificity are therefore gated explicitly.
- The pilot uses a 100-row fold0 holdout and cannot resolve 0.002 MAE by itself;
  the decision relies on the paired bootstrap and the direction of all three
  macro metrics, and a GO only advances to the independent three-seed gate.
- This is a single bounded form, not a claim that all external-lexicon or all
  ranking signals fail if it is NO-GO.
