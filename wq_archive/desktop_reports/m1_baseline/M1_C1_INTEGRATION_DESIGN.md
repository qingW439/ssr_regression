# M1_C1_INTEGRATION_DESIGN

Status: **design only; no C1 GPU training authorized yet**
Target: CAIRO-style Scale-Decoupled Rank Calibration (SDRC), tested against the complete
S/R/R_full baseline.

## 1. Current computation path

```text
text -> tokenizer -> UVR RoBERTa encoder -> pooled feature
     -> regression head -> V/A/D prediction
     -> (RankUp) ARC branch: pairwise logits -> labeled/unlabeled ranking loss
     -> joint L1 + ARC optimization
```

R's failure is in the **joint** scale/order path: ARC improves order and extreme spread,
but the shared regression scale over-disperses the middle.

## 2. C1 insertion point

SDRC changes only the training objective and adds a deterministic calibration stage; the
encoder, tokenizer, data, budget, and readout stay frozen.

### Stage 1: rank-only score

- Reuse the UVR encoder and the existing 3D ARC head.
- Keep labeled pairwise ranking and confidence-filtered unlabeled ranking.
- Set the pointwise L1 weight to 0 for the score model.
- Define the continuous score per dimension as `s_d = logit_d(class 0) - logit_d(class 1)`
  (a monotone scalar; only order is used).
- No new parameters beyond the existing ARC head.

### Stage 2: isotonic scale recovery

- For each outer fold and dimension, fit `IsotonicRegression` on the 400 TRAIN scores to
  the 400 TRAIN VAD targets.
- Use 4-fold cross-fitting inside the 400 to check map stability; final map fit on all
  400.
- Apply to the 100 outer-holdout scores.
- The outer 100 labels are never used to fit the map.

### Calibration control

- `R + isotonic`: fit the same map to R's existing regression predictions. This isolates
  the effect of calibration from the rank-only score.
- `SDRC identity`: skip isotonic, use the score's raw linear scaling; tests whether the
  gain is only calibration.

## 3. Implementation plan

- Add `--rank-only` and `--score-output` to a **copy** of
  `train_rankup_official_rda.py`; do not modify the frozen R/R_full trainer.
- Save `train_scores.npy`, `holdout_scores.npy`, and `score_config.json`.
- Add `fit_isotonic.py` that reads those arrays and the 400 labels, fits per-dimension
  maps, and writes `oof_predictions.parquet` in the standard schema.
- Reuse the existing OOF validator, metric code, and fold manifests.

## 4. Controls and tests

Required:

| Control | Purpose |
|---|---|
| S | matched supervised |
| R | ARC + L1 |
| R_full | ARC + RDA |
| R + isotonic | calibration-only |
| SDRC rank-only + isotonic | proposed |
| SDRC no unlabeled | unlabeled ablation |
| SDRC shuffled unlabeled pairs | negative control |
| SDRC identity calibration | score-scale test |

Numerical tests:

- score shape is `[B, 3]`, finite, and monotone-equivalent to ARC logits;
- isotonic map is non-decreasing and bounded to `[0, 1]`;
- closing the C1 switch reproduces the R prediction path exactly;
- no outer-holdout label enters stage 1 or stage 2 fitting;
- gradient test: stage-1 loss has no L1 term and ARC gradients are finite.

## 5. Cost

- Stage 1: same 3200/16/1e-5 base budget as R; no extra parameters.
- Stage 2: isotonic regression on 400×3 values, negligible CPU.
- Pilot: seed0 five folds, then seed1/2 only after a GO.
- Estimated 5-fold pilot: about 30–35 GPU minutes plus calibration.

## 6. Failure modes

- Rank-only score loses too much information; isotonic cannot recover MAE.
- 400 labels are too few for a stable per-dimension isotonic map.
- CCC drops while MAE improves; not admissible.
- The gain is reproduced by `R + isotonic`; then the rank-only stage is not the cause.
- Unlabeled ablation removes the gain; no unlabeled component.

## 7. Gate

The stage-2 diagnostic already shows headroom (R+isotonic 0.1884 vs R 0.1981 on 13
folds). The next step is a seed0 five-fold rank-only + isotonic pilot against R+isotonic
and S. No full 3-seed run until that pilot passes Macro-MAE, CCC, and unlabeled-ablation
gates.
