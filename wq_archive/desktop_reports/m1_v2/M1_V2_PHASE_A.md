# M1-v2 Phase A: residual-structure diagnostic

Status: **COMPLETE for seed 0, folds 0 and 1 (the two pre-fixed smoke folds).**
No formal 3×5 OOF is claimed here; those are Phase B.

## 0. What was run

- Data: EmoBank, `lb=500`, seed 0, outer folds 0 and 1 (100 held-out labels each,
  never used below), 400 outer-train labels per fold.
- Diagnostic query set `Q`: the same 320/80 stratified split used by the earlier
  P0/P1/P2 diagnosis (`split_320_80`, seed `20261111`), so 80 labeled queries.
- `Q` labels are used **only** for scoring. `Q` texts do not enter any fit, anchor
  bank, or the U–U graph.
- The remaining 320 labels are split into 4 stratified groups (78–81 each). For
  each `j`, `f_j` is trained on the other 3 groups (~240 labels), 3200 steps,
  UVR init, batch 16, LR 1e-5, WD 5e-4, layer decay 0.75, then a fixed 96-step
  supervised readout on its 240 training labels. `f_j` then predicts `H_j`, `Q`,
  and the real U pool.
- Retrieval geometry: frozen UVR-SimCSE mean-pooled, L2-normalized features.
- Corrections: VRRC Local Intercept (`k=50`, `tau=0.1`, `shrink=0.5`), residual
  sign `r = y - f_j(x)`; U–U graph mutual kNN (`k_UU=10`, positive cosine,
  row-normalized, no self loops), one propagation with `beta=0.25`.
- Permutation control: per `j`, the U correction rows are permuted with a fixed
  seed (graph and correction marginal preserved), then propagated with the same
  graph. Query side reads the same way from the permuted U field.
- Global controls: per-dim median residual over all `H_j` anchors, and a global
  per-dim affine fit on `H_j`.

## 1. U-pool / graph audit

| Item | Value |
|---|---:|
| U intersection IDs | 6657 |
| Unique U texts | 6579 |
| Duplicate-text groups | 51 (max repeat 16) |
| U IDs overlapping any outer holdout | 0 |
| U texts exactly matching a labeled text (seed 0) | 34 rows (0.51%) |
| U nodes with ≥1 mutual U–U neighbor | 98.33% |
| Q queries with ≥1 U neighbor | 100% |

Duplicate-text U rows are given a zero direct correction in Phase B so that an
exact label duplicate cannot act as a free anchor. They remain in U for training.

## 2. Result: same-ID macro MAE on the 80 diagnostic queries

`Δ` is against raw `f_j` (negative = correction helps). MAE is on the official
[1,5] scale; the model is trained on normalized [0,1].

| Fold | raw | global median | global affine | VRRC local intercept | U–U graph | graph permuted |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 0.185464 | 0.185608 (+0.000144) | 0.185388 (−0.000076) | 0.186445 (+0.000980) | 0.186368 (+0.000904) | 0.186196 (+0.000732) |
| 1 | 0.170227 | 0.169163 (−0.001064) | 0.168895 (−0.001332) | 0.170503 (+0.000277) | 0.170390 (+0.000163) | 0.170448 (+0.000221) |
| mean | 0.177846 | 0.177386 (−0.000460) | 0.177142 (−0.000704) | 0.178474 (+0.000628) | 0.178379 (+0.000533) | 0.178322 (+0.000476) |

Direct comparison of the two things M1 needs:

| Comparison | fold 0 | fold 1 | reading |
|---|---:|---:|---|
| local intercept − global median | +0.000836 | +0.001340 | local is **worse** than a single global correction |
| U–U graph − local intercept | −0.000077 | −0.000113 | graph adds essentially nothing |
| U–U graph − permutation | +0.000172 | −0.000058 | real graph is **not** better than permutation |

## 3. Per-dimension behaviour

Mean over the two folds (MAE):

| Method | V | A | D |
|---|---:|---:|---:|
| raw | 0.19671 | 0.17413 | 0.16270 |
| global median | 0.19675 | 0.17252 | 0.16289 |
| global affine | 0.19958 | 0.17033 | 0.16151 |
| local intercept | 0.19668 | 0.17663 | 0.16212 |
| U–U graph | 0.19658 | 0.17637 | 0.16219 |
| permuted | 0.19651 | 0.17603 | 0.16242 |

The local corrections leave V/D essentially unchanged and **degrade A**
(+0.0025 over raw). The only positive global effect is also on A (fold 1,
+0.0032 from median). CCC moves in the opposite direction: local/graph raise
macro CCC by ~0.007–0.009 while lowering MAE, i.e. they re-distribute variance
without improving point error.

`Q` prediction SD is 0.054/0.036/0.024 (V/A/D) versus label SD 0.097/0.064/0.058,
so the 240-label teacher is strongly shrunk; a global affine fitted on `H_j`
recovers little because the slope is attenuated by teacher noise.

## 4. Leave-one-out residual locality on the labeled anchors

The query test above can be confounded by the 80-query sample. A stronger, label-only
test asks: **within one `H_j`, can an anchor's own residual be predicted from its
labeled neighbours better than from a single global constant?** All residuals in
`H_j` come from the same `f_j`, so this is a clean LOO test with no cross-model
mismatch. `k=50`, `tau=0.1`; the permutation control shuffles the residual rows
while keeping the neighbour graph.

Macro MAE of predicting the held-out anchor residual:

| Fold | local kNN | global median | permuted residuals |
|---|---:|---:|---:|
| 0 | 0.18246 | **0.18186** | 0.18983 |
| 1 | 0.18493 | **0.17926** | 0.18421 |

Local neighbours are **worse than a global constant** on both folds (+0.0006,
+0.0057). Per-anchor correlations between a residual and its neighbour average
are small and change sign across `j` and dimensions. The residual is not a
locally smooth field even on labeled anchors, which explains why the U–U graph
cannot help: it is smoothing noise.

## 5. Verdict

The Phase A gate asks whether the residual has **local** structure and whether
the **real U–U neighbourhood** adds information beyond a global correction.

Both answers are negative on the two smoke folds:

1. A single global median (or affine) is as good as, or better than, the VRRC
   Local Intercept. The residual is predominantly a global level/bias, not a
   local field.
2. The U–U graph is statistically indistinguishable from the permutation control
   (differences ≤ 0.0002 MAE, opposite signs across folds). The graph is not
   carrying label-relevant residual information at `k_UU=10`, `beta=0.25`.
3. The only reproducible direction is A: local corrections over-correct arousal.

Consequence for Phase B: the graph arm is retained as a **transfer test**, not as
a method with Phase A support. The Phase B question becomes whether ordinary
pseudo-label training transfers (it does in the pilot) and whether any correction
variant adds anything on top of it (pilot says no).
