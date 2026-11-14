# RESEARCH_0009 ORDRANK: Gate 0 NO-GO (2026-11-05)

## 0. Conclusion

**ORDRANK is NO-GO at the pre-registered Gate 0. No GPU training was launched,
no matched-control pilot was trained, and no seeds 1/2 or five-fold work was
started.**

The frozen zero-shot source carries a real ordinal signal on V and D
(Spearman 0.724 / 0.308; pairwise sign accuracy 0.781 / 0.616; macro |rho|
0.367 vs 0.280 for the dimension-swap control). Gate 0 nevertheless fails on
**G3**: at lambda = 1 the pairwise rank-loss gradient is **13.00x** the
supervised L1 gradient, outside the frozen [0.01, 10] admissibility band. The
calibrated 2% lambda would be 0.00154, so the signal is strong rather than
vanishing, but the pre-registered gate is a hard stop and was not relaxed
after seeing the ratio.

## 1. Candidate and frozen protocol

- Candidate: **ORDRANK**, a dimension-weighted pairwise logistic ranking term
  on the frozen zero-shot MLM VAD scores of the 6657 unlabeled EmoBank train
  sentences, added to the matched 96-step pure-supervision readout from the
  frozen UVR-SimCSE base.
- Information source: `outputs/zsl/weak_scores.parquet` from RESEARCH_0007
  (frozen roberta-base MLM, fixed 24-adjective list, 3 fixed cloze templates).
  No EmoBank labels, no student/teacher prediction, no DEV/TEST.
- Why new: ZSL passed Gate 0 on this source but failed Gate 1 because its
  absolute-level MSE further compressed an under-dispersed readout. LexRank
  used a rank loss but its NRC-VAD source had signal in only V and stopped at
  Gate 0. ORDRANK is the missing combination: a source that passes the
  two-dimension Gate 0 with a scale-free ordering objective.
- Pre-registration:
  `docs/M1_ORDRANK_PREREG_20261105.md`, sha256
  `f5d7fc2c4e0ec2f47b4af06d44001e5c39959a3af910f3836d995345898d9c81`.
  All thresholds were frozen before any Gate 0 metric was computed.
- Matched control (`ctrl`): same frozen `base.pth`, same 96 steps/lr/batch/
  optimizer/data order, lambda_u=0, same dummy unlabeled and rank forward.
  Defined but **not trained** because Gate 0 stopped the candidate.
- Negative control (`shuf`): identical weak-score matrix with rows permuted
  across the 6657 unlabeled sentences (seed 20261105), same loss/weights,
  independently calibrated. Defined but not trained.

## 2. Gate 0 results (offline; train-400 only; no holdout labels)

### 2.1 Rank signal on the 400 training labels

| Dim | Spearman rho | Pearson | Pairwise sign accuracy | Dim-swap rho |
|---|---:|---:|---:|---:|
| V | **0.7241** | 0.6747 | **0.7808** | 0.3742 |
| A | 0.0684 | 0.0820 | 0.5257 | 0.1273 |
| D | **0.3082** | 0.3212 | **0.6158** | 0.3391 |

- Active dimensions (|rho| >= 0.30): **V, D**; weights (rho^2 normalized):
  V 0.8467, D 0.1533.
- Macro |rho| 0.3669 vs dimension-swap 0.2802 (difference 0.0867).
- G1 pass, G2 pass. A is inactive and remains supervised-only.

### 2.2 Optimisation budget and non-degeneracy

| Check | Result | Frozen requirement | Pass |
|---|---|---:|---|
| G3 gradient ratio at lambda=1 | **13.0031** | in [0.01, 10] | **fail** |
| Calibrated lambda for 2% ratio | 0.001538 | -- | -- |
| G4 tie fraction (calibration batch) | V 0.0 / D 0.0 | < 0.50 each | pass |

G3 is the only failing check. The uncalibrated rank term is 1.3x above the
upper bound. Because the band is part of the frozen admission rule, the
candidate stops here; the loss was not rescaled and the pilot was not run.

### 2.3 Decision

`G1 = true`, `G2 = true`, `G3 = false`, `G4 = true` -> **NO-GO**.
Per the frozen rule: no GPU training, no matched-control pilot, no seeds 1/2,
no five-fold, and no scan of tau, pair fraction, dimension subset, weights or
lambda.

## 3. Interpretation and scope

- The zero-shot source has genuine ordinal V/D information: sign accuracy is
  0.781 for V and 0.616 for D, and the macro signal exceeds the dimension-swap
  control by 0.087. The failure is **not** absence of rank signal.
- The failure is the scale of the pre-registered rank loss: at tau=0.05,
  top-50% pair selection and equal pair averaging, the unit-weight gradient is
  13x the supervised gradient. A 2% lambda (0.00154) would make it trainable,
  but admitting that would require changing the gate after seeing the ratio.
- This is a bounded negative result for **this exact loss form and gradient
  budget**. It does not show that ordinal distillation from zero-shot scores
  cannot work. A future candidate could pre-register a normalized rank loss
  (e.g., divide by pair count, or a larger tau) with its own Gate 0, matched
  control and Gate 1; that would be a new candidate, not a repair of this one.
- The A dimension is inactive (rho 0.068), so any macro gain from this source
  would be diluted by an unchanged A. This limitation was stated before the
  result.

## 4. Integrity

- No DEV/TEST read; no holdout labels used in Gate 0, active-dimension
  selection, weights or gradient calibration; holdout text is not in the
  unlabeled corpus.
- No historical model or baseline overwritten; no checkpoint written.
- The Supervisor held `/root/autodl-tmp/rankup_project/supervisor_gpu.lock`;
  the Worker did not re-acquire it. Gate 0 used the idle RTX 4090 for
  label-free forward/backward probes only, with no optimizer step.
- `run_history.jsonl` records the Gate 0 run as
  `R20261105-RESEARCH0009-ORDRANK-GATE0` (status `no_go`, exit code 0).

## 5. Artifacts

- `/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-ordrank/docs/M1_ORDRANK_PREREG_20261105.md`
- `/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-ordrank/docs/M1_ORDRANK_RESULT_20261105.md`
- `/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-ordrank/outputs/ordrank/ordrank_gate0.json`
- `/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-ordrank/outputs/ordrank/logs/ordrank_gate0.log`
- `/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-ordrank/scripts/vad_research/ordrank_gate0.py`
- `/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-zsl/outputs/zsl/weak_scores.parquet`
- `/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-comp2/outputs/auto_search/run_history.jsonl`

## 6. Status

`ORDRANK = NO-GO (Gate 0, G3)`; `M1 = NOT_COMPLETED`. No GPU pilot, no GO claim.
