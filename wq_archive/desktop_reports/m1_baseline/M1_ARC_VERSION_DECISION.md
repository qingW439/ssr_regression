# M1_ARC_VERSION_DECISION

Phase 5, Task 3. Branch: **B — training implementation error**

## 1. Finding

`RankUp-3D-adapted-v1` labeled ARC loss does not build pair logits. It broadcasts the
per-sample logits `[B,3,2]` against the pair-target matrix `[B,B,3]`. The deterministic
test shows the v1 loss prefers reversed logits (1.946 vs 0.613), while the corrected
pairwise loss prefers correct logits (0.091 vs 2.757).

Therefore:

- v1 R/R_full are **not valid RankUp-3D baselines**;
- v1 P1/P2 are not a clean mechanism diagnosis;
- the v1 45/45 frozen results remain preserved but are marked `ARC_BUG_V1`, not used as
  the M1 direct baseline.

## 2. v2 implementation

`train_rankup_official_v2.py` and `train_causal_pilot_v2.py` now:

- build explicit pair logits `logits[:,None,:,:] - logits[None,:,:,:]`;
- keep the official class-0 target convention;
- keep the same unlabeled pair path, RDA path, token masking, budget and readout;
- save the ARC head for independent rank-accuracy recheck;
- change no other protocol setting.

## 3. Executed and pending

Completed:

- v2 P1/P2: 3 seeds × fold0/fold1, 12 units, matched 320/80 with 96-step readout.
- v2 P1: 0.177573 ± 0.006613 MAE, rank accuracy 0.708.
- v2 P2: 0.186030 ± 0.008288, rank accuracy 0.710; P2−P1 = +0.008456, 6/6 worse.

Pending (host became unreachable during the R/R_full v2 runner):

- v2 R: 15 units.
- v2 R_full: 15 units.
- No v2 45/45 baseline freeze yet.

## 4. Status

- Implementation audit: complete.
- v2 P1/P2: complete.
- v2 R/R_full: **BLOCKED_RESOURCE**, not complete.
- C1 method candidate may be pre-registered, but no C1 GPU module until v2 R/R_full is
  validated.
- No `C1_GO`, no `M1_COMPLETED`.

## 5. Preservation

- v1 code and results retained.
- v2 writes only to `outputs/rankup_m1_v2/` and `causal_v2/`.
- Frozen 45/45 files are not overwritten.

## 6. v2 completion (later update)

v2 R and R_full are complete: 15/15 each. R v2 = 0.186333; R_full v2 = 0.185048; S = 0.180800. v2 R/R_full are the corrected RankUp references. v2 P1/P2 are complete; v1 remains audit-only. The first C1 candidate (URCR) is pre-registered but no C1 pilot has been run.
