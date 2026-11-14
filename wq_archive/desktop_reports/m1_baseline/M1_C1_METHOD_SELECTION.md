# M1_C1_METHOD_SELECTION

Status: **FIRST CANDIDATE SELECTED — PILOT NOT YET RUN**
Prerequisite: corrected `RankUp-3D-adapted-v2` R/R_full 15/15 each is complete.
No C1 GPU module has been started.

## 1. Verified failure point

Corrected v2, 3 seeds × fold0/fold1, 320/80, 96-step readout:

- P1 (L1 + labeled ARC) = 0.177573 ± 0.006613; P1−P0 = **−0.004733** (5/6 better).
- P2 (+ unlabeled ARC) = 0.186030 ± 0.008288; P2−P1 = **+0.008456** (6/6 worse).
- P2 rank accuracy = 0.710 (above chance), margin = 5.54; labeled ARC is useful.
- P2 CCC = 0.487 vs P1 0.448, SD ratio 0.781 vs 0.608, tail 0.259 vs 0.277, but
  mid-60% MAE 0.126 vs 0.104 and R² 0.179 vs 0.254.
- P2 ARC/L1 gradient ratio of means = 5.59 (mean per-step 8.84), nearly orthogonal.

The failure is specific: **unlabeled ARC improves order/tail but its classifier-margin
gradient over-disperses the continuous VAD scale and hurts the middle range.** Labeled ARC
is not the problem.

## 2. Candidate A: Unlabeled Rank-Contrastive Regularization (URCR)

Source mechanism: [ConR: Contrastive Regularizer for Deep Imbalanced Regression
(ICCV 2023)](https://arxiv.org/abs/2309.06651), official code
[github.com/BorealisAI/ConR](https://github.com/BorealisAI/ConR).

ConR models label/rank similarity in **feature space** rather than applying a classifier
margin to pseudo-labels. URCR adapts that idea to unlabeled text:

- keep L1 and the beneficial labeled ARC unchanged;
- replace only the **unlabeled ARC classifier loss** with a feature-space contrastive
  regularizer;
- build unlabeled pairs from the weak view, keep only high-confidence rank relations;
- penalize feature disagreements proportional to the pseudo-rank similarity;
- no unlabeled regression target, no pseudo-scale head, no extra parameters.

Insertion point: pooled UVR feature after the encoder, before the VAD head. The loss acts
on the shared representation but not on a pseudo-VAD scale.

Why it should address the failure:

- it preserves the order information that P2 already learns (rank accuracy 0.710);
- it removes the unlabeled classifier margin that pushes the encoder/output scale;
- L1 remains the only continuous-scale objective, so mid-range location is anchored;
- it is distinct from RankUp ARC (classifier margin), SSR-RCUS (local ranking
  consistency), SDRC (isotonic calibration), DSPR (prototypes), and ordinary RDA.

## 3. Necessary controls

| Control | Purpose |
|---|---|
| P1: L1 + labeled ARC | matched base |
| P1 + URCR | candidate A |
| P1 + URCR, no-ULB | unlabeled contribution |
| P1 + URCR, shuffled pairs | relation-specificity |
| P1 + random feature regularizer, same capacity | non-rank feature control |
| P1 + unlabeled ARC (P2) | original failure reference |

## 4. Minimal pilot

- seed0 fold0, fixed 320/80 inner split;
- UVR, 3200/16/1e-5/WD5e-4/layer-decay0.75;
- same 96-step readout;
- one fixed ConR temperature/weight selected only on the 320 inner-train via the
  pre-registered small budget; no outer 100/DEV/TEST;
- first compare P1 vs P1+URCR; only if MAE improves and mid-MAE improves, run no-ULB and
  shuffled controls;
- then seed0 five-fold; only then seed1/2.

Falsification:

- no MAE gain over P1;
- mid-60% MAE not improved;
- no-ULB or shuffled pairs reproduce the gain;
- CCC/R² collapse;
- feature regularizer with random pairs matches it.

## 5. Gate

The prerequisite is satisfied: v2 R 0.186333 and R_full 0.185048, 15/15 each. Before the
pilot, check the ConR official implementation against its paper. No `C1_GO`; no
`M1_COMPLETED`.

## 6. Output-rank diagnostic result

The separate P1U_m0 arm (unlabeled ARC CE replaced by continuous output hinge, margin 0) was tested on seed0/fold0. It scored 0.190616 vs P1 0.189408 and P2 0.199865: it beats P2 only, not P1. Marked **MITIGATION_ONLY**; stopped, no margin/weight search. This does not establish URCR and does not change the C1 no-GO state. URCR remains the pre-registered next candidate but has not been run.

## 7. Phase 6 outcome

The offline ARC-vs-regression disagreement audit could not run: the P1_v2 double-head checkpoint and pair logs are missing. It is marked **INSUFFICIENT_EVIDENCE / BLOCKED_ASSET**, not a failure of the ARC signal. URCR remains unrun; no new training.
