# M1-v2 asset audit

Date: 2026-11-14. Host: `connect.westc.seetacloud.com:24569`, RTX 4090 24 GB,
project `/root/autodl-tmp/rankup_project`.

## 1. Protocol and frozen baseline

| Item | Value |
|---|---|
| Dataset | EmoBank, 8062 labeled texts |
| Label budget | 500 per seed, seeds 0/1/2 |
| Outer split | 5 folds × 100 holdout, 400 train |
| Base recipe | UVR-SimCSE RoBERTa-base, 3200 steps, batch 16, LR 1e-5, WD 5e-4, layer decay 0.75 |
| Readout | 96 supervised steps, batch 16, LR 5e-6, WD 0.01, fixed final step |
| Primary metric | macro MAE on [1,5] (labels normalized [0,1]; MAE ×4) |
| DEV / TEST | not used in any M1 training or selection |

Frozen 45/45 OOF, re-verified on this host by merging the five fold predictions per seed:

| Method | seed 0 | seed 1 | seed 2 | mean |
|---|---:|---:|---:|---:|
| S (UVR + L1) | 0.180867 | 0.180118 | 0.181415 | **0.180800** |
| R (RankUp-3D ARC, corrected v2) | 0.185736 | 0.187227 | 0.186034 | **0.186333** |
| R_full (ARC + RDA) | 0.184120 | 0.185690 | 0.185333 | **0.185048** |

The per-fold CSV (45 rows) matches these merged values exactly. R is the only
formal comparison baseline; S is a reference, not an M1 arm.

## 2. Cross-fit predictor (`f_j`)

The method needs residuals on labeled anchors that are out-of-sample, and U
predictions from the **same** predictor. Four cross-fit units per outer fold:

- Phase A smoke: outer train 400 → query `Q` 80 → remaining 320 → 4 groups of
  78–81; each `f_j` trains on ~240 labels.
- Phase B: outer train 400 → 4 groups of 98–102; each `f_j` trains on ~300 labels.
- Every `f_j` is a full RankUp-3D-architecture UVR regression model (no ARC, no
  unlabeled loss) trained 3200 steps with the protocol recipe, followed by the
  same fixed 96-step supervised readout.
- `f_j` sees only its 3 groups. `Q`, the outer holdout, and `H_j` are excluded
  from its fit. Manifests are saved per unit under
  `m1_v2_assets/splits/{A,B}_s{seed}_f{fold}/manifest_j{j}.json`.

**Why not the frozen-ridge surrogate.** A frozen-UVR linear probe (ridge) was
tested first. It reaches 0.18–0.20 macro MAE but its prediction SD is only
0.02–0.05 versus label SD ≈ 0.13; its residuals are dominated by shrinkage and
are not the residuals of the model being corrected. That would violate the
"same predictor" constraint in spirit. The full-architecture cross-fit teacher
has prediction SD 0.054/0.033/0.025 (V/A/D) and residual SD 0.053–0.068, which
is the right scale. The cost is 60 auxiliary units for 3×5, accounted separately
from the 60 M1 formal units.

**Known asymmetry.** `f_j` trains on ~300 labels while the M1 student trains on
400. The teacher is therefore slightly weaker. This is inherent to
cross-fitting without touching the outer holdout; it is reported, not hidden.
The 96-step readout is included in `f_j` so that the teacher's inference path
matches the student's.

## 3. U pool and leakage checks

| Item | Value |
|---|---:|
| U intersection IDs | 6657 |
| Unique texts | 6579 |
| Duplicate-text groups | 51, max repeat 16 |
| U ID overlap with any outer holdout | 0 |
| U text exactly matching a labeled text (seed 0) | 34 rows (0.51%) |
| U text overlap with DEV | 20 texts (ID overlap 0) |
| U graph coverage (mutual kNN k=10) | 98.33% |
| U graph nodes with no mutual neighbor | 111 |

Exact-label-duplicate U rows get a zero direct correction in Phase B, so a
duplicate cannot act as a free anchor. They stay in U for the unlabeled loss.
DEV/TEST are never read.

## 4. VRRC Local Intercept

Reused from `Semi-Supervised-Regression/scripts/vad_research/p2_calibration.py`:

- cosine similarity on L2-normalized frozen UVR features;
- `k=50`, `tau=0.1`, softmax weights;
- residual `r = y - pred`, weighted mean `c`, output `pred + 0.5*c`
  (`shrink=0.5`), intercept only, no affine slope.

Historical evidence (DEV, 500-label model, not OOF): anchor-only raw 0.169460 →
VRRC 0.166864. In the same table, global affine was 0.165494 and local
intercept 0.167751; the local gain is real but not uniquely local. This M1-v2
run therefore treats "local > global" and "real graph > permutation" as the
things to prove, not the existence of any calibration gain.

## 5. P1 / prior arms

- P1_v2 (`L1 + labeled ARC`, 320/80, seed0 fold0) = 0.189408; P2_iso = 0.197288.
  These are 320/80 inner-split diagnostics, not the formal 400/100 OOF.
- The formal closed arm for M1-v2 is retrained `off` (same M1 entry, no U), not
  P1. P1 is not reused.
- Phase 7 (UVC/UCR/RDA) and Phase 8 (L–U/L–L interpolation) were
  `MITIGATION_ONLY` / `PILOT_NO_GAIN`; no configuration from them is promoted.

## 6. Open risks

1. **Teacher weaker than student** (300 vs 400 labels). If pseudo targets are
   below the student's own accuracy, unlabeled training can only help as a
   regularizer. This is measured, not assumed.
2. **Target shrinkage.** Raw U targets have SD 0.054/0.033/0.025; the student's
   readout on 400 real labels is what restores variance. Base and readout are
   reported separately for this reason.
3. **Tiny correction magnitude.** Mean |d| ≈ 0.005–0.007 normalized against
   residual SD 0.053–0.068. A null correction result is therefore plausible
   even if the graph is built correctly.
4. **Host load.** Host load average 40+ during the formal run; unit wall time
   varied 7–12 min. No result is selected on wall time.
