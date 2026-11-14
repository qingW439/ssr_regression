# M1_PHASE7_FINAL

Status: **`M1_NOT_BUILT`**
Reason: all three pre-registered A candidates are `MITIGATION_ONLY`; no A reached the
integration gate. B was not started. Formal OOF was not started. No `C1_GO`, no
`M1_COMPLETED`.

## 1. PRECHECK

- Host: RTX 4090 24GB, fresh data sync verified; 45/45 frozen OOF present.
- v2 reference: P1_v2 seed0/fold0 = 0.189408; P2_v2 = 0.199865.
- The original P2 unlabeled pool contained **3 exact validation texts** (4 rows after
  duplicates), so P2 was not used as a clean control.
- Built isolated `train_ulb_iso.parquet`: 7,558 rows, 0 validation text/ID overlap.
- New control `P2_iso` (original unlabeled ARC on the isolated pool) = **0.197288**.
- P1_v2 has no unlabeled pool and is unaffected; it is the closed arm.
- All A candidates use the same 320/80 split, UVR init, 3200/16/1e-5/WD5e-4/0.75, and
  96-step readout. No outer holdout/DEV/TEST.

## 2. A candidates (one single-fold unit each)

| Arm | Mechanism | Macro-MAE | Δ vs P1 | Δ vs P2_iso | Mid MAE | Tail MAE | CCC | Decision |
|---|---|---:|---:|---:|---:|---:|---:|---|
| P1_v2 | labeled ARC, no unlabeled | **0.189408** | 0 | −0.007880 | **0.100596** | 0.320004 | 0.414871 | closed arm |
| P2_iso | original unlabeled ARC, isolated pool | 0.197288 | +0.007880 | 0 | 0.135890 | 0.284251 | 0.480932 | control |
| A1 UVC | weak→strong VAD MSE consistency | 0.193435 | **+0.004027** | −0.003853 | 0.106253 | 0.320538 | 0.414871 | MITIGATION_ONLY |
| A2 UCR | feature-space soft rank contrastive | 0.190961 | **+0.001553** | −0.006327 | 0.100672 | 0.322563 | 0.404230 | MITIGATION_ONLY |
| A3 RDA | quantile-aligned unlabeled VAD pseudo-bank | 0.191855 | **+0.002447** | −0.005433 | 0.101427 | 0.311884 | 0.429065 | MITIGATION_ONLY |

All three beat P2_iso but none beats the matched closed arm P1_v2. A2 is closest
(+0.001553), but it is outside the 0.0015 borderline band and its mid-MAE is not improved
by 0.001. A3 improves tail by 0.00812 but increases overall MAE and mid-MAE; not enough.

## 3. Decision

- No A reaches `A_READY_FOR_INTEGRATION`.
- Do not run A confirmation (seed1/2): the first fold already fails the primary comparison.
- Do not select B: B is only considered after A confirmation.
- Do not run formal OOF or modify frozen R v2.
- No M1 model is claimed. The A candidate budget (3 mechanisms) is exhausted.
- This is not evidence that all unlabeled ranking is useless; it is evidence that these
  three specific constructions do not add MAE gain over the labeled-ARC closed arm on
  this split.

## 4. What is reusable

- P1_v2 0.189408 single-fold reference.
- P2_iso 0.197288 isolated control; old P2 0.199865 is contaminated and not a gate.
- UVC/UCR/RDA single-fold checkpoints and logs under `causal_phase7/` on the host.
- R v2 formal 0.186333 and frozen 45/45 remain untouched.
- `M1_PHASE7_A_RESULTS.csv`; `M1_PHASE7_RESUME_QUEUE.json`.

## 5. Restart condition

A new A mechanism requires a new authorization/round. It must be a different unlabeled
signal than UVC/UCR/RDA and must beat the matched P1 closed arm, not merely P2_iso. No
margin/weight search on the three failed configurations is permitted.
