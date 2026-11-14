# M1_PHASE6_DISAGREEMENT_AUDIT

Phase 6 offline diagnostic. Status: **INSUFFICIENT_EVIDENCE / BLOCKED_ASSET**
No training was started. No frozen asset was modified. No inner-validation labels were
used to choose anything.

## 1. Required asset

The requested diagnostic needs the `P1_v2` `seed0/fold0` checkpoint that contains **both**
the ARC head and the VAD regression head at the same checkpoint stage:

- ARC head for weak-view V/A/D pseudo direction and confidence;
- regression head for strong-view V/A/D predicted direction;
- the fixed 320/80 split and the 80 validation IDs.

## 2. Asset audit

| Item | Availability | Finding |
|---|---|---|
| `P1_v2` seed0/fold0 base with ARC + regression | **missing** | v2 P1/P2 checkpoints were not copied from the old host; new host has only v2 P1U |
| `P1_v2` seed0/fold0 readout | missing | Readout does not contain ARC head |
| `P1_v2` per-pair ARC/regression log | missing | No pair-level log was saved |
| `P1_v2` predictions/readout metrics | available | 80 IDs and readout metrics only; cannot recover ARC |
| v1 `causal_p0p1p2/seed0_P1_fold0/base.pth` | available | **invalid**: `ARC_BUG_V1`, rank 0.3963, no `arc` key |
| `P1U_m0` `causal_v2/seed0_P1U_fold0/base.pth` | available | has ARC head, but is a **different arm** trained with output-rank loss; not P1_v2 |
| R v2 `off_b3v2_seed0_fold0/base.pth` | available | no ARC head saved; not P1_v2 |

The old host containing the v2 P1/P2 checkpoints was lost. The P1P2 results were copied,
but checkpoints were not. The P1U checkpoint cannot substitute for P1_v2 because it was
trained with the output-rank objective.

## 3. Per-dimension table

No valid P1_v2 pairs could be generated, so the table is intentionally empty:

| Dim | Valid pairs | ARC–reg agreement | Disagreements | ARC correct / reg wrong | ARC wrong / reg correct | Mid | Tail | Status |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| V | — | — | — | — | — | — | — | NOT_COMPUTABLE |
| A | — | — | — | — | — | — | — | NOT_COMPUTABLE |
| D | — | — | — | — | — | — | — | NOT_COMPUTABLE |

No directions or masks were generated from a substitute head, and no validation labels
were read for this audit.

## 4. Decision

**`INSUFFICIENT_EVIDENCE`** (missing required P1_v2 double-head checkpoint and pair log).

Do not:

- retrain P1_v2;
- use the v1 ARC (it is `ARC_BUG_V1`);
- use P1U or R v2 ARC as a proxy;
- use regression output as ARC;
- select a different fold because it is available;
- start URCR, component B, M2, or tourism experiments.

## 5. Unblock condition

Restore one of:

1. `P1_v2 seed0/fold0 base.pth` with `model` and `arc` keys; or
2. a per-pair log containing ARC scores, regression scores, weak/strong view IDs, and the
   fixed split.

Then rerun the pre-registered offline audit on the existing 80 validation IDs. No model
update is needed.

## 6. What this does not imply

This is an asset failure, not evidence that ARC has no correction advantage. The existing
v2 rank accuracy (0.710) and P2/P1U results remain valid, but they cannot answer the
pair-level ARC-vs-regression question.
