# RESEARCH_0010 pre-registration: ZSPA (Zero-Shot Profile Augmentation)

> Written before any Gate-0 correlation, any optimizer step and any GPU pilot.
> Frozen at the moment of upload; the SHA256 of this file is written into every
> Gate-0 and pilot JSON. Thresholds below may not be changed after seeing data.
> One candidate, one configuration, seed0/fold0 only. No DEV/TEST access.
> The Supervisor holds `/root/autodl-tmp/rankup_project/supervisor_gpu.lock`;
> the Worker does not re-acquire it and runs GPU commands directly.

## 1. Hypothesis / why this candidate

Component-1 (UVR-SimCSE) is frozen GO. All component-2 candidates so far changed
the unlabeled *target* (teacher pseudo-labels P0/JACF, PMI lexicon LAWS, document
neighbour labels DAWS, NRC-VAD LexRank, zero-shot absolute weak scores ZSL,
pairwise rank ORDRANK) or the representation (ASC, RMSC, CxT, FGRC, VAT). Every
one either failed a signal gate or degraded the readout. The two diagnosed
failure modes are:

1. the auxiliary target carries no information beyond the 400 labels and the
   student's own function (P0/JACF/LAWS/DAWS/RMSC), so it only smooths; or
2. the auxiliary target is an under-dispersed absolute level (ZSL: std 0.059 /
   0.013 / 0.018 vs true 0.098 / 0.053 / 0.057), so MSE distillation compresses
   the prediction variance and lowers CCC.

ZSL nevertheless showed that the frozen MLM + adjective source is **real and
specific**: on the 400 fold-0 training labels it reached Spearman V 0.724,
D 0.308, macro 0.367 vs 0.280 for a dimension-swap control, and at pilot time it
beat the row-permuted control by +0.0136 macro-CCC. The source is informative;
the *absolute-level MSE target* was the wrong use of it.

**ZSPA changes the role of the same label-free source from a target to an input.**
Instead of distilling 3 scalar weak scores into the output, the full 24-adjective
x 3-template log-probability profile is compressed on the **unlabeled corpus**
and appended as a small side input to the regression readout. The 400 labels
learn the mapping (including its scale), so no pseudo-label is created and no
fixed affine calibration is imposed. This directly removes the failure mode that
closed ZSL and does not repeat any target-based candidate.

The scientific question: *does the zero-shot adjective profile carry linear
affect information that is not already decodable from the frozen UVR pooled
feature, and can a small learned residual branch exploit it without hurting the
matched pure-supervision readout?*

## 2. Information source (label-free)

- Corpus: the 6657 unlabeled train sentences (intersection of `lb500_s0/s1/s2`
  `train_ulb`), same `corpus_sha256` as previous candidates.
- Frozen model: `/root/autodl-tmp/rankup_project/pretrained/roberta-base`
  (`RobertaForMaskedLM`, no VAD labels, no fine-tuning).
- Fixed adjectives (single-token filtered at runtime), identical to RESEARCH_0007:
  - V_high: good, happy, pleasant, nice, great, wonderful, positive, enjoyable
  - V_low: bad, sad, unpleasant, awful, terrible, horrible, negative, boring
  - A_high: excited, energetic, active, alert, intense, lively, aroused, stimulated
  - A_low: calm, quiet, still, sleepy, dull, peaceful, relaxed, tired
  - D_high: strong, dominant, confident, powerful, certain, assertive, superior, bold
  - D_low: weak, submissive, uncertain, powerless, hesitant, passive, inferior, afraid
- Fixed templates (exactly as ZSL):
  - ` The writer sounds <mask>.`
  - ` Overall, it feels <mask>.`
  - ` The emotion is <mask>.`
- For each sentence and template, the raw feature is `log P(adjective | context)`
  at the mask position (72 values = 24 adjectives x 3 templates).
- **The 400 training labels and the 100 fold-out texts are scored with the same
  frozen MLM.** Holdout scoring is label-free inference and uses no holdout
  label; the holdout text is not part of the 6657 unlabeled corpus.

## 3. Side-feature construction (frozen, no labels)

All transforms are fit on the **6657 unlabeled corpus only**, before any label
is touched:

1. Z-score each of the 72 raw log-probability columns with the corpus mean/std,
   then fit PCA with 12 components on the corpus; transform corpus, 400 train
   and 100 holdout. (The PCA basis and scaling are fixed by unlabeled data.)
2. For each template t and dimension d (V/A/D), compute the pole aggregate
   `agg[d,t] = mean(logP(high_d)) - mean(logP(low_d))`; z-score each of the 9
   columns with the corpus mean/std.
3. Side vector = 12 PCA components + 9 z-scored aggregates = **21 dimensions**,
   all finite and standardized on the corpus.
4. No label, no student prediction, no teacher output enters this transform.

## 4. Model and matched controls

Base: `outputs/simcse_e0/seed0_fold0/base.pth` (UVR-SimCSE, 1600 supervised steps,
sha256 `43db126e...`), tokenizer/encoder from `pretrained/roberta-base-simcse`.

Model: unchanged `RobertaVADRegressor` plus a side branch

```
pred = head(dropout(meanpool(encoder(x)))) + side_head(side)
side_head = nn.Linear(21, 3, bias=False), zero-initialized
```

- The side branch is zero at step 0, so the candidate starts exactly at the
  matched control.
- Optimization: encoder + main head lr **5e-6**, weight decay 0.01; side_head lr
  **1e-3**, weight decay 0.01. The side lr is fixed a priori because the branch is
  freshly initialized and must move from zero within 96 steps (5e-6 would move
  < 5e-4 total); it is **not** tuned or scanned. 96 steps, batch 16, clip 1.0,
  AdamW, identical data order and dropout seed for all arms.
- `ctrl`: same model, same 96 steps, side vector replaced by zeros (the side
  branch receives zero input and therefore stays exactly zero), lambda_u = 0.
  This is the matched pure-supervision control.
- `zspa`: real side vectors, same everything.
- `shuf`: side-feature rows permuted within the 400 train rows and, independently,
  within the 100 holdout rows (seed 20261105); same marginal, same compute,
  sentence-profile pairing destroyed. Negative control.
- Evaluation: seed0 fold0, 100 fold-out rows, Student Raw is the decision basis;
  Student Final (existing VRR post-processing) is reported only and cannot
  rescue a Raw failure. DEV/TEST are never read.

## 5. Gate 0 (offline information gate, no optimizer step)

Purpose: test whether the 21-d side vector adds linear information to a
**label-free** encoder, so the gate cannot be contaminated by the 1600-step
supervised base. Feature encoder: `pretrained/roberta-base-simcse` (trained on
unlabeled text only), mean-pool, L2-normalized, 400 fold-0 training sentences.

- Outer 5-fold CV on the 400 training rows (KFold, shuffle, seed 20261105).
- Ridge alpha selected by an inner 5-fold CV on each outer training part from the
  fixed grid {0.1, 1, 10, 100, 1000}; alpha is shared by the three arms within a
  fold (no arm-specific tuning beyond the same rule).
- Arms: `base` (768-d), `base+zspa` (789-d), `base+shuf` (789-d, side rows
  permuted among the 400).
- Metrics on the 400 OOF predictions, **1-5 original scale** (MAE multiplied by 4,
  as in the project metric convention; CCC/R^2 scale-free).

Frozen checks (all required):

- **G1 gain**: `base+zspa` vs `base`: macro-MAE <= **-0.0015** AND macro-CCC >=
  **+0.0030**.
- **G2 specificity**: `base+zspa` vs `base+shuf`: macro-MAE <= **-0.0010** OR
  macro-CCC >= **+0.0020**.
- **G3 non-degeneracy**: all side values finite; every column std > 1e-8; max
  absolute pairwise column correlation < 0.98; PCA-12 explained variance > 0.50.

Any failure => Gate 0 NO-GO, no GPU pilot, no threshold relaxation, no change of
word list / template / PCA-k / alpha grid.

Known limitation stated before the result: this gate uses the label-free SimCSE
encoder, which is weaker than the supervised base; it measures information
content, not the size of the pilot effect.

## 6. Gate 1 (bounded seed0/fold0 GPU pilot, the only GO decision)

Three arms (`ctrl`, `zspa`, `shuf`), 96 steps each, one fixed configuration.
GO_CANDIDATE requires **all** of:

1. `zspa - ctrl` Student Raw macro-MAE <= **-0.0020** on the 1-5 original scale
   (equivalently <= -0.0005 on the 0-1 scale);
2. `zspa - ctrl` Student Raw macro-CCC >= **+0.0050**;
3. `zspa` beats `shuf`: macro-MAE <= -0.0010 OR macro-CCC >= +0.0030 (1-5 scale);
4. no per-dimension Student Raw R^2 < **-0.10** for `zspa`;
5. no dimension's SD ratio (`SD_pred/SD_true`) is lower than `ctrl` by more than
   **0.03** (a pure variance shrink is not a gain);
6. the gain is present in Student Raw (Final only reported).

A paired bootstrap (B=10000, seed 20261105) over the 100 OOF rows is reported for
dMAE/dCCC/dR2. Because n=100 cannot resolve a 0.002 effect, CI support is **not**
a Gate-1 condition; it is deferred to the 3-seed x 5-fold V2 admission. This is
stated before the pilot so that a point-estimate GO is a screening decision, not
a claim that M1 has passed V2.

Any failure => **NO-GO**, stop the candidate immediately: no seeds 1/2, no
five-fold, no lr / side-lr / PCA-k / alpha / word-list / template / weight scan.

## 7. Discipline and logging

- No DEV/TEST read; no holdout label used for scoring, PCA, alpha, early
  stopping, or selection; holdout text is used only as label-free input at
  inference, exactly like the encoder itself.
- No historical model/checkpoint/prediction is overwritten. New worktree
  `Semi-Supervised-Regression-zspa`, branch `m1/zspa`, from `8cd2a34`.
- Every run appends one JSONL line to
  `/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-comp2/outputs/auto_search/run_history.jsonl`
  with id, timestamp, command/config/script hashes, status, exit code, metrics and
  artifact paths. Append only.
- The Supervisor GPU lock is held by the Supervisor; the Worker runs the
  protected commands directly and never wraps them in `flock`.

## 8. Assets

- Scorer: `scripts/vad_research/zspa_score.py`
  -> `outputs/zspa/side_features.parquet`, `outputs/zspa/zspa_meta.json`
- Gate 0: `scripts/vad_research/zspa_gate0.py`
  -> `outputs/zspa/zspa_gate0.json`, `outputs/zspa/logs/zspa_gate0.log`
- Pilot: `scripts/vad_research/train_zspa_fold.py` and
  `scripts/vad_research/zspa_summarize.py`
  -> `outputs/zspa/seed0_fold0/{ctrl,zspa,shuf}/oof_predictions.parquet`,
  `.../zspa_metrics.json`, `outputs/zspa/zspa_summary.json`
- Result doc: `docs/M1_ZSPA_RESULT_20261105.md`
