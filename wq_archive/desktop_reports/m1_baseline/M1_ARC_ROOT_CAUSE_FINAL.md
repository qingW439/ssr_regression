# M1_ARC_ROOT_CAUSE_FINAL

Phase 5 final diagnosis, based on the corrected `RankUp-3D-adapted-v2` ARC loss.
Status: **H1 confirmed and fixed; H3/H4 supported; C1 not yet selected**

## 1. Implementation finding

The v1 labeled ARC loss never constructed pair logits. `p0 [B,B,3]` broadcast against
`logp [B,3,2]`; the deterministic test shows v1 loss prefers reversed logits
(1.946 vs 0.613), while the corrected pairwise loss prefers correct logits
(0.0907 vs 2.757). See `M1_ARC_IMPLEMENTATION_AUDIT.md`.

Consequences:

- v1 R/R_full are not valid RankUp-3D baselines;
- v1 P1/P2 rank accuracy (0.387/0.370) was produced by the broken loss;
- v1 results are retained as audit evidence only.

## 2. Corrected matched diagnosis

P0 is L1-only and is unchanged (no ARC path). P1/P2 use v2. 3 seeds × fold0/fold1,
320/80, 96-step readout.

| Arm | Macro-MAE | CCC | Pearson | R² | SRCC | SD ratio | Mid-60% MAE | Tail MAE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| P0 L1 only (6) | 0.182307 ± 0.007639 | 0.4094 | 0.4655 | 0.2113 | 0.4318 | 0.5909 | 0.1099 | 0.2822 |
| P1 L1 + labeled ARC v2 (6) | **0.177573 ± 0.006613** | 0.4485 | 0.5067 | 0.2542 | 0.4712 | 0.6083 | 0.1042 | 0.2767 |
| P2 + unlabeled ARC v2 (6) | 0.186030 ± 0.008288 | **0.4870** | 0.5077 | 0.1788 | 0.4710 | **0.7806** | **0.1261** | **0.2590** |

Paired ΔMAE:

| Comparison | Per-unit ΔMAE | Mean | Worse |
|---|---|---:|---:|
| P1 − P0 | −0.00742, −0.00493, −0.00983, −0.00642, +0.00059, −0.00039 | **−0.004733** | 1/6 |
| P2 − P1 | +0.01046, +0.00935, +0.00503, +0.01098, +0.00040, +0.01451 | **+0.008456** | 6/6 |
| P2 − P0 | +0.00304, +0.00443, −0.00480, +0.00456, +0.00099, +0.01412 | **+0.003723** | 5/6 |

Per-dimension:

| Arm | V MAE | A MAE | D MAE | V CCC | A CCC | D CCC |
|---|---:|---:|---:|---:|---:|---:|
| P0 | 0.1921 | 0.1929 | 0.1619 | 0.672 | 0.270 | 0.287 |
| P1 v2 | **0.1876** | **0.1872** | **0.1579** | 0.690 | 0.309 | 0.347 |
| P2 v2 | 0.1910 | 0.2004 | 0.1667 | **0.732** | **0.340** | **0.389** |

## 3. Attribution

- **H1 implementation error: CONFIRMED.** The v1 labeled loss was broken; v2 fixes it.
- **H2 labeled ranking ineffective: REJECTED.** Corrected P1 improves P0 by −0.00473 MAE
  in 5/6 paired units and improves all dimensions.
- **H3 unlabeled pseudo-ranking distorted: SUPPORTED.** P2 is worse than P1 in 6/6 units.
- **H4 joint optimization interference: SUPPORTED.** P2 rank accuracy is high (0.710), but
  P2 raises SD ratio 0.608 → 0.781 and worsens mid-60% MAE 0.104 → 0.126; unlabeled ARC
  improves tail/CCC while degrading the middle.
- **H5 ranking quality without continuous benefit: SUPPORTED.** P2 rank accuracy 0.710 and
  margin 5.54, yet its continuous MAE is worse.

Primary cause: **the unlabeled ARC branch is accurate in ranking but its gradient
over-disperses the continuous VAD scale, especially the middle range.** This is not the
labeled ARC; labeled ARC is beneficial.

## 4. Gradient evidence

v2, shared encoder, before clipping, including loss weights:

| Arm | L1 mean | ARC mean | Ratio of means | Mean per-step ratio | Median | Cosine |
|---|---:|---:|---:|---:|---:|---:|
| P1 | 1.796 | 4.591 | 2.556 | 3.785 | 3.570 | 0.087 |
| P2 | 1.881 | 10.515 | 5.590 | 8.835 | 7.386 | 0.031 |

The unlabeled branch dominates shared updates and is nearly orthogonal to L1. This is a
mechanism clue supported by the paired MAE and SD/CCC pattern, not a standalone proof.

## 5. Status and next

- v2 P1/P2: complete.
- v2 R/R_full: running; 30 units under the frozen protocol.
- v2 R becomes the sole direct M1 baseline only after 15/15 OOF validation.
- C1: **not selected**. The target is now specific: keep the useful unlabeled ordering
  (tail/CCC) while preventing mid-range over-dispersion and pointwise MAE loss.
- No C1/C2 GPU module before v2 R/R_full validation.

## 6. v2 R/R_full status

The v2 R and R_full 15/15 reruns were started after the audit but the host became unreachable. They are **BLOCKED_RESOURCE** and not part of the frozen baseline. No v1 result is promoted to replace them. The candidate A design is pre-registered in M1_C1_METHOD_SELECTION.md but no C1 pilot has been run.

## 7. Corrected v2 RankUp baseline (15/15 each)

| Arm | Macro-MAE | CCC | R2 | SD ratio |
|---|---:|---:|---:|---:|
| S (reference) | 0.180800 | 0.4247 | 0.2200 | 0.6093 |
| R v2 (corrected ARC) | 0.186333 | 0.4660 | 0.2320 | 0.8355 |
| R_full v2 (corrected ARC + RDA) | **0.185048** | **0.4703** | **0.2380** | **0.8346** |

v2 fixes the pair-loss bug and improves R from v1 0.191318 to 0.186333; RDA adds another 0.0013. Both remain worse than S on MAE and still over-disperse, so the unlabeled branch remains the prioritized failure. v2 R/R_full are now the sole corrected RankUp references; v1 is audit-only.
