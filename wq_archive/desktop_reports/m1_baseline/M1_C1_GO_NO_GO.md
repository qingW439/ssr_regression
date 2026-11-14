# M1_C1_GO_NO_GO

Decision: **C1 NOT ADMITTED / URCR PILOT PENDING**
No `C1_GO`. No `C1_CANDIDATE_GO`. No `M1_COMPLETED`.

## 1. Corrected baseline

- v1 labeled ARC: implementation bug; v1 R/R_full audit-only.
- v2 R: **0.186333** MAE (15/15).
- v2 R_full: **0.185048** (15/15).
- S reference: **0.180800**.
- v2 P1: **0.177573** (6 units; P1−P0 = −0.004733, 5/6 better).
- v2 P2: **0.186030** (6 units; P2−P1 = +0.008456, 6/6 worse).

## 2. Confirmed failure

Labeled ARC is useful. Unlabeled ARC is consistently harmful despite accurate ranking
(accuracy 0.710): it raises CCC/SD/tail but worsens mid-range MAE (0.126 vs 0.104) and
R² (0.179 vs 0.254). ARC/L1 gradient ratio is 5.59 by means and 8.84 by mean per-step
ratio; the unlabeled branch dominates shared updates.

## 3. State

- Candidate A: **URCR** (ConR-style feature-space rank-contrastive regularization),
  pre-registered in `M1_C1_METHOD_SELECTION.md`.
- Minimal pilot not started; it requires only the seed0 fold0 320/80 P1 vs P1+URCR
  comparison first.
- No C2, M2, or tourism training.
- No `C1_GO`, no `M1_COMPLETED`.

## 4. Output-rank m0 single-fold result

Seed0/fold0, 320/80, readout: P1 0.189408, P2 0.199865, P1U 0.190616. Candidate − P1 = +0.001208 (worse); candidate − P2 = −0.009249 (better). Mid-60% MAE worsens vs P1 (+0.004283); tail improves vs P1 (−0.007748) but worsens vs P2 (+0.031851). Decision: **MITIGATION_ONLY**. Stop this configuration; no margin/weight search, no 3-seed expansion. This is not a C1 GO and does not establish an independent unlabeled MAE gain.

## 5. Phase 6 offline ARC-vs-regression audit

**INSUFFICIENT_EVIDENCE / BLOCKED_ASSET.** The P1_v2 seed0/fold0 double-head checkpoint (ARC + regression) and pair logs are missing. The available v1 P1 base is ARC_BUG_V1; P1U and R v2 are different arms and cannot substitute. No training was started; no labels were used for selection. The per-dimension diagnostic table is empty (NOT_COMPUTABLE). Unblock by restoring the P1_v2 base checkpoint or pair-level ARC/regression log.
