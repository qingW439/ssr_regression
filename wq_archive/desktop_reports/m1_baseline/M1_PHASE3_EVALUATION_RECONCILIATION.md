# M1_PHASE3_EVALUATION_RECONCILIATION

Phase 4, Task 1. Status: **completed**.
No formal baseline was modified. GPU is available on the new server; P0/P1/P2 was
executed after this audit.

## 1. Raw MAE mismatch: root cause

Frozen 45/45 OOF:

| Arm | Frozen Macro-MAE |
|---|---:|
| S | 0.180800 |
| R | 0.191318 |
| R_full | 0.186847 |

Phase 3 "raw":

| Arm | Phase3 base-only | Frozen | Difference |
|---|---:|---:|---:|
| S | 0.182280 | 0.180800 | +0.001480 |
| R | 0.196120 | 0.191318 | +0.004802 |
| R_full | 0.190680 | 0.186847 | +0.003833 |

Cause: **Phase 3 loaded `base.pth` and predicted directly, skipping the official
96-step readout.** The frozen OOF is the readout output. This is systematic:

- 38 official-base folds vs frozen OOF: 0.02388–0.04415 MAE difference, mean 0.03349.
- 7 rebuilt-base folds: 0.02275–0.04982, mean 0.03300.
- Every official fold differs; no single bad checkpoint.

Therefore Phase 3 calibration is **`BASE_ONLY_CALIBRATION`**, not official-model
calibration. The frozen results remain valid and were not overwritten.

## 2. Calibration data audit

| Check | Finding |
|---|---|
| Training scores | `base.pth` of the same fold; no 96-step readout |
| Test scores | same base model; consistent with train, not official readout |
| 7 rebuilt units | S seed0 5 folds, R seed0 fold0/1; separate `calib_repro/`, deltas 0.023–0.050 |
| Cross-fit | 4-fold **recalibrator** refit inside 400; encoder not retrained; not full-model cross-prediction |
| Labels | same normalized V/A/D, metrics ×4 |
| Isotonic | per dimension, `out_of_bounds="clip"`, [0,1] |

The large inner-vs-outer gap (≈0.025 vs ≈0.18) confirms that an in-sample calibrator
does not transfer; it is not a C1 result.

## 3. Pilot fairness

The old A/B/C pilot used 320/80 without readout. S/R/R_full references used 400/100 with
96-step readout. That comparison is **`NON_MATCHED_REFERENCE`** and was removed from C1
admission. The new P0/P1/P2 diagnosis is the matched replacement:

- same 320/80 inner split;
- same UVR initialization;
- same 3200/16/1e-5/WD5e-4/layer-decay0.75;
- same 96-step readout;
- same seeds/folds;
- outer 100 never used.

## 4. New-server baseline verification

The new server contains the 45/45 OOF files. Recomputing the three means gives exactly:

| Arm | Recomputed | Frozen |
|---|---:|---:|
| S | 0.180800 | 0.180800 |
| R | 0.191318 | 0.191318 |
| R_full | 0.186847 | 0.186847 |

No baseline was retrained or overwritten. The 45 readout checkpoints were not re-run for
calibration because the P0/P1/P2 diagnosis does not depend on that auxiliary analysis.

## 5. Corrected evaluation status

- Raw mismatch: **resolved** (base vs readout).
- Calibration: auxiliary, **base-only**; a corrected readout calibration remains optional,
  not a blocker for P0/P1/P2.
- Pilot fairness: old A/B/C comparison **invalid as baseline comparison**; matched
  P0/P1/P2 now provides the causal evidence.
- Frozen 45/45: verified on the new server.
- P0/P1/P2: executed (see `M1_ARC_ROOT_CAUSE_FINAL.md`).

Do not cite Phase 3 calibration as official model calibration. Do not use the old A/B/C
vs S/R comparison for C1 admission.
