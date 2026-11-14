# M1_ARC_CAUSAL_DIAGNOSIS

Phase 4, Task 2. Status: **completed**
Scope: matched internal 320/80, 3 seeds; P0/P1 also fold1; 96-step readout; no TEST/DEV.
Final causal report: `M1_ARC_ROOT_CAUSE_FINAL.md`.

## 1. Executed arms

- P0: L1 only (6 units: 3 seeds × fold0/fold1).
- P1: L1 + labeled ARC (6 units).
- P2: L1 + labeled ARC + unlabeled ARC (3 units: 3 seeds × fold0).
- Same UVR initialization, 3200/16/1e-5/WD5e-4/layer-decay0.75, 96-step readout.

## 2. Result

| Comparison | Mean ΔMAE | Seeds/folds worse | Verdict |
|---|---:|---:|---|
| P1 − P0 | −0.000221 | 3/6 | labeled ARC **INSUFFICIENT_EVIDENCE**; sign reverses across seeds/folds |
| P2 − P1 | +0.010566 | 3/3 | unlabeled ARC **consistent negative transfer** |
| P2 − P0 | +0.007902 | 3/3 | unlabeled ARC negative even against L1-only |

P2 also raises CCC (0.502 vs 0.446), SD ratio (0.863 vs 0.619) and tail performance
(0.252 vs 0.276), while worsening mid-60% MAE (0.135 vs 0.112) and R² (0.139 vs 0.214).
This is the confirmed mid-range over-dispersion.

## 3. Implementation caveat

The measured labeled-ARC rank accuracy is **0.387** (P1) and **0.370** (P2), below chance
0.5, while P2's margin rises from 1.28 to 2.86. This means the ARC branch in this
implementation is not learning the intended order reliably. The unlabeled negative
transfer is still robust, but it cannot be described as “useful ranking converted badly”
until the score orientation / pair-target convention is checked.

## 4. Decision

- Root cause for the current RankUp-3D: **unlabeled ARC branch**, not labeled ARC.
- Labeled ARC: `INSUFFICIENT_EVIDENCE`.
- No C1 method is selected from this diagnosis; do not build a module until the ARC
  implementation/score convention is resolved.
- No baseline modified.
