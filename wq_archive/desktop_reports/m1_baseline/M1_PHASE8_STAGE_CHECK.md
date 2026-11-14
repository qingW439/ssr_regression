# M1_PHASE8_STAGE_CHECK

Post-hoc **asset-only** check. No training, no optimization step, no readout rerun.
Purpose: decide whether Phase 8 failed at base or only after readout, and whether an
existing short-step gradient record supports a specific implementation repair.

## 1. Base vs readout (same seed0/fold0, same 80 IDs)

| Arm | Base MAE | Readout MAE | Δbase vs P1 | Δreadout vs P1 | Base CCC | Readout CCC |
|---|---:|---:|---:|---:|---:|---:|
| P1_v2 | **0.196972** | **0.189408** | 0 | 0 | 0.443166 | 0.414871 |
| P2_iso | 0.208796 | 0.197288 | +0.011824 | +0.007880 | 0.473571 | 0.480932 |
| L–U | 0.201119 | 0.198524 | **+0.004147** | **+0.009116** | 0.424218 | 0.401927 |
| L–L | 0.197170 | 0.192418 | **+0.000198** | +0.003010 | 0.433141 | 0.434790 |

Segment values:

| Arm | Base mid | Base tail | Readout mid | Readout tail |
|---|---:|---:|---:|---:|
| P1_v2 | **0.118946** | **0.307033** | **0.100596** | 0.320004 |
| L–U | 0.124072 | 0.311540 | 0.110813 | 0.322456 |
| L–L | 0.123020 | 0.309036 | 0.107266 | 0.309885 |

## 2. Conclusion on stage

L–U is already worse than P1 at **base** (+0.004147), and the gap grows after the
96-step readout (+0.009116). L–L is essentially tied at base (+0.000198) and also worse
after readout. The expected base-stage gain is absent; this is not a readout-stage
objective mismatch. The readout is not the cause.

## 3. Parameter-update check

Existing `result.json` gradient diagnostics record only **L1 vs labeled ARC** norms and
cosine; they do **not** isolate the interpolation loss. No short-step mix-gradient record
was saved. Therefore:

- implementation path is statically consistent with the registered spec:
  `z_mix` goes through `model.head(model.dropout(z_mix))`; L–U target uses
  `no_grad`/detach; L–L target uses real labels; the added term is `0.1 * L1`;
- but there is **no stored short-step evidence** proving the exact encoder/head gradient
  split of the mix term.

This is an asset limitation, not an implementation-error finding. No one-point repair is
justified by the existing record.

## 4. Decision

**Phase 8 remains `PILOT_NO_GAIN`, and is formally closed.**

- no λ revision;
- no top-5 → top-1 revision;
- no readout remeasurement;
- no new training;
- no B or formal OOF.

The next unlabeled candidate must supply a defensible external/matched signal, not merely
a new consistency, ranking, or interpolation of the current model's own predictions.
