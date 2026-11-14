# M1_C1_CALIBRATION_CONTROL

Phase 3, Task 1. CPU/GPU inference only; no training. All calibration uses the 400
outer-train rows for fitting and the 100 outer-holdout rows for evaluation. No DEV/TEST.
Calibrator: per-dimension isotonic regression, `out_of_bounds="clip"`, `y_min=0`, `y_max=1`.

## 1. Same-fold set

All three methods are evaluated on the same 15 seed×fold units. Seven units required a
rebuilt base because the original base checkpoint was not retained:

- S seed0 fold0–4 (5 units)
- R seed0 fold0–1 (2 units)

They were rebuilt in `outputs/rankup_m1/calib_repro/` under the frozen recipe; the
official OOF files and checkpoints were not modified. The rebuilt predictions differ
from the historical OOF by 0.023–0.050 MAE on these units (GPU nondeterminism / script
state); both are retained. Calibration uses each model's own 400/100 predictions
consistently; formal baseline values remain the frozen 45/45 results.

## 2. Raw vs isotonic (15 folds)

| Method | Raw MAE | Iso MAE | ΔMAE | Raw CCC | Iso CCC | Raw R² | Iso R² | Raw SD | Iso SD |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| S | 0.18228 | **0.17755** | **−0.00473** | 0.41795 | 0.39379 | 0.19277 | 0.21736 | 0.6118 | 0.5348 |
| R | 0.19612 | 0.18680 | **−0.00932** | 0.48504 | 0.47634 | 0.07127 | 0.14440 | 0.8921 | 0.8000 |
| R_full | 0.19068 | 0.18177 | **−0.00891** | 0.48494 | 0.47351 | 0.11592 | 0.18351 | 0.8411 | 0.7446 |

Isotonic improves every model, but **S+Isotonic remains the best** (0.17755). R+Isotonic
(0.18680) is still +0.0092 worse than S+Isotonic; R_full+Isotonic (0.18177) is +0.0042
worse. Calibration alone does not close the gap.

## 3. Per-dimension

| Method | V raw→iso MAE | A raw→iso MAE | D raw→iso MAE | V CCC | A CCC | D CCC |
|---|---:|---:|---:|---:|---:|---:|
| S | 0.1983→0.1952 | 0.1877→0.1829 | 0.1608→0.1545 | 0.654→0.622 | 0.345→0.321 | 0.255→0.238 |
| R | 0.2139→0.2033 | 0.2002→0.1918 | 0.1742→0.1652 | 0.712→0.710 | 0.413→0.398 | 0.330→0.321 |
| R_full | 0.2034→0.1946 | 0.1988→0.1901 | 0.1699→0.1606 | 0.718→0.708 | 0.409→0.394 | 0.328→0.318 |

Isotonic helps all dimensions. The CCC cost is small (0.009–0.024) but consistent.

## 4. Middle vs tail quintiles

R+Isotonic vs S+Isotonic, V quintiles (MAE):

| Arm | q0 low | q1 | q2 | q3 | q4 high |
|---|---:|---:|---:|---:|---:|
| S iso | 0.3044 | 0.1172 | 0.1280 | 0.2720 | 0.3276 |
| R iso | 0.2642 | 0.1702 | 0.1595 | 0.2476 | 0.2436 |
| R_full iso | 0.2606 | 0.1516 | 0.1492 | 0.2456 | 0.2541 |

R iso is better at the **high** V tail and low tail, but still worse in the middle
quintiles q1/q2. S iso's very high tail is worse because isotonic on S further compresses
it; this is a separate S calibration artifact, not a C1 gain. A and D show the same
pattern: R/R_full iso improve extremes, but the middle remains behind S iso.

## 5. Fitting and isolation checks

- Calibrator fit: 400 outer-train rows only.
- Evaluation: disjoint 100 outer-holdout rows.
- Outer-holdout labels are loaded only to evaluate the already-calibrated predictions.
- Inner 4-fold cross-fitting was computed on the 400 rows for stability; the final map is
  fit on all 400. The cross-fit inner MAE is stored in `m1_calibration_control.json`
  (`trainfit`), not mixed with the outer-holdout result.
- `out_of_bounds="clip"` was used; no extrapolation beyond [0,1].
- Score source for each fold is the model's own regression output (raw), not an OOF
  prediction from another fold.
- Rebuilt-unit calibration is marked by `ckpt="repro"` in the JSON; it is not silently
  mixed with the official units.

### Inner-fit vs outer-holdout sensitivity

| Method | Inner 4-fold calibrated MAE | Outer calibrated MAE | Gap |
|---|---:|---:|---:|
| S | 0.0253 | 0.1776 | **0.1523** |
| R | 0.0278 | 0.1868 | **0.1590** |
| R_full | 0.0265 | 0.1818 | **0.1553** |

The inner cross-fit is fit on the same 400 rows the model trained on; it is not a
generalization estimate. The large gap shows that a calibrator fit on in-sample scores
does not transfer to the outer holdout. Any C1 claim must use held-out scores for
calibration fitting (nested/cross-fitted by outer fold), not in-sample train scores.
This further weakens the case for a calibration-only C1.

## 6. Conclusion for C1

Isotonic calibration is a **necessary control, not a C1 mechanism**:

- it improves R by 0.0093 MAE, but also improves S by 0.0047;
- S+iso remains stronger than R+iso and R_full+iso;
- the improvement is post-hoc and uses no unlabeled learning.

The C1 mechanism must therefore beat **S+iso**, **R+iso**, and **R_full+iso**, not only
raw R. The rank-only pilot in `M1_C1_RANK_ONLY_PILOT.csv` tests that stronger bar.
