# M1_ROOT_CAUSE_REPORT

Phase 2 of the M1 research pipeline. Basis: complete 3-seed OOF for S, R, R_full
(45/45 units, 1,500 paired samples). No TEST. UVR 0.171056 is an external reference with
a different 1600×64 recipe and is not used for matched mechanism attribution.

## 1. Global matched comparison

| Arm | Macro-MAE | Pearson | CCC | R² | SRCC | SD ratio |
|---|---:|---:|---:|---:|---:|---:|
| S | **0.180800 ± 0.000651** | 0.473620 | 0.424674 | **0.219982** | 0.443445 | 0.609299 |
| R | 0.191318 ± 0.002958 | **0.499886** | **0.490534** | 0.133935 | **0.471233** | **0.854955** |
| R_full | 0.186847 ± 0.003774 | 0.497410 | 0.484992 | 0.163583 | 0.469983 | 0.806925 |

Paired ΔMAE:

- R − S: **+0.01052**, 95% fold-cluster CI [+0.00557, +0.01570].
- R_full − S: **+0.00605**, CI [+0.00193, +0.01087].
- R_full − R: **−0.00447**, CI [−0.00683, −0.00254].

R is worse than S on MAE in all three seeds while improving Pearson/CCC and widening the
SD ratio. RDA partially corrects the widening but does not recover S-level MAE.

## 2. Where the error changes

| Dimension | S MAE | R MAE | R_full MAE | R−S (per seed) |
|---|---:|---:|---:|---|
| V | 0.1953 | 0.2068 | 0.1989 | **+0.01150** (+0.0089 / +0.0189 / +0.0067) |
| A | 0.1875 | 0.1963 | 0.1940 | **+0.00882** (+0.0110 / +0.0124 / +0.0031) |
| D | 0.1596 | 0.1708 | 0.1677 | **+0.01124** (+0.0135 / +0.0100 / +0.0102) |

The RankUp regression is worse in every dimension; the effect is not one dimension
trading off against another. D is the weakest dimension for all arms.

## 3. The key pattern: extremes improve, the middle degrades

True-label quintile MAE:

| Dim/bin | S | R | R_full | reading |
|---|---:|---:|---:|---|
| V low | 0.3047 | **0.2624** | 0.2643 | R better |
| V q2 | **0.1331** | 0.1713 | 0.1578 | R worse |
| V q3 | **0.1334** | 0.1729 | 0.1632 | R worse |
| V high | 0.2730 | **0.2569** | 0.2522 | R better |
| A low | **0.2756** | 0.2884 | 0.2822 | R worse |
| A q2 | **0.1183** | 0.1435 | 0.1372 | R worse |
| A q3 | **0.1143** | 0.1430 | 0.1402 | R worse |
| A q4 | **0.1476** | 0.1606 | 0.1608 | R worse |
| A high | 0.2953 | **0.2532** | 0.2603 | R better |
| D low | **0.2209** | 0.2249 | 0.2256 | R slightly worse |
| D q2 | **0.0969** | 0.1231 | 0.1205 | R worse |
| D q3 | **0.0889** | 0.1170 | 0.1126 | R worse |
| D q4 | **0.1188** | 0.1350 | 0.1286 | R worse |
| D high | 0.2653 | 0.2467 | **0.2423** | R better |

R moves extreme predictions outward (reduces tail bias) but **over-disperses the middle
50–60%**, where most samples and most MAE mass sit. This is the opposite of the earlier
"tail compression" diagnosis, which described S. R fixes part of S's compression and
pays for it with mid-range pointwise error.

Supporting facts:

- R improves 679/1500 samples and worsens 821/1500; the mean loss is not driven by a few
  outliers (top 10% error share is ~22% for S, R, R_full alike).
- SD ratio rises 0.609 → 0.855; CCC rises +0.066; MAE rises +0.0105. This is a
  **variance/ordering gain traded against location accuracy**.
- R_full's RDA reduces SD ratio to 0.807 and recovers 0.0045 MAE, but still leaves
  +0.0061 versus S. RDA is a partial calibration, not a fix.

## 4. Failure categories

### A. Continuous tail distortion — VERIFIED, but R over-corrects

S compresses both tails (V low bias +0.273 / high −0.242). R reduces this to +0.136 /
−0.156 but over-spreads the middle. The failure is a **continuous calibration conflict**,
not a one-sided compression.

### B. Semantic understanding — INSUFFICIENT_EVIDENCE

Heuristic regex groups (negation 9.7%, contrast 7.2%, intensifier 5.1%) show slightly
higher error for both S and R; the groups are not validated semantic annotations and do
not isolate a RankUp-specific mechanism. No defensible semantic claim is made.

### C. Multi-dimensional relation — VERIFIED

R improves Pearson/CCC in all dimensions but worsens MAE in all dimensions. This is a
clear **ranking-to-regression objective conflict**: pairwise order is better, pointwise
location is worse. D's R² is negative (−0.097), so the rank branch distorts D's
continuous scale.

### D. Unlabeled negative transfer — VERIFIED at the output level, mechanism partial

R differs from S only by ARC/unlabeled ranking (same encoder, data, budget, readout).
The matched OOF therefore isolates the ARC branch: it changes dispersion and order, not
MAE. RDA (unlabeled distribution alignment) reduces the damage, which is consistent with
the branch acting on the pseudo-label/scale path. No gradient-norm causal proof is
claimed; it is an output-level attribution, not a claim that gradients are the sole cause.

### E. Representation/input — NOT THE PRIMARY CAUSE

Short texts are harder for every arm (S 0.199 vs R 0.213 in the shortest quartile), but
the R−S gap exists in every length quartile. Text length does not explain the failure.

## 5. Unique priority failure

**RankUp-3D's ARC branch improves pairwise order/variance at the extremes but loses
mid-range continuous localization; its ranking objective has no scale-aware anchor that
preserves pointwise VAD location.**

This failure:

- reproduces in all 3 seeds and all 3 dimensions;
- accounts for the full +0.0105 MAE gap;
- localizes to the ARC ranking branch (R vs S matched);
- is not M2 pseudo-label reliability (RDA only partially fixes it; the remaining issue is
  the ranking-to-regression objective itself);
- is not the already-exhausted "tail compression" route (R is over-dispersed, not
  compressed);
- is not solved by JACF/ACLDP/PLQ/DSPR;
- has a testable repair direction: make the ranking signal **scale-aware and
  mid-range-anchored**, rather than adding another global pseudo-label loss.

## 6. Answer to the Phase 2 question

> RankUp-3D 在低标注 VAD 回归中，最需要改进的具体问题是什么？

It is **not** "the tails are compressed." It is:

**The ARC ranking branch improves ordering and extreme-tail spread but over-disperses the
middle of the VAD range, so continuous mid-range MAE degrades even though Pearson/CCC
rise. The next component must preserve RankUp's ordering benefit while restoring
scale-aware, pointwise mid-range calibration.**

No component is selected here; Phase 3 will search only for mechanisms matching this
failure.
