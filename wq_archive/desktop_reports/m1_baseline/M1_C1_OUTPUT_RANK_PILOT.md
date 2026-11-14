# M1_C1_OUTPUT_RANK_PILOT

Phase 5 follow-up: one new GPU unit on seed0/fold0, 320/80.
Decision: **`MITIGATION_ONLY`**
No C1_GO, no formal 3-seed expansion.

## 1. Protocol and reuse verification

- Outer fold0 train = 400; fixed inner 320 train / 80 validation; outer 100 unused.
- P1_v2 and P2_v2 predictions reused from the completed v2 320/80 diagnostic.
- Reuse check: P1/P2 each have 80 unique IDs; candidate candidate has exactly the same
  80 IDs; P1/P2 macro-MAE 0.189408/0.199865 match their saved eval files.
- Candidate: P1_v2 + ULB_OutputRank_m0.
- Candidate code SHA256: `5065855d57a2b96139107cd16005b1ab98ae4997bfc50d62865d942b574a44f6`.
- P1/P2 v2 code SHA256: `c9d3680aa3dc1c0b1249d904484b1bf9d06e6d3d667e8309b634fdccae76bf2f`.
  The candidate adds only the output-rank loss; it does not change the P1/P2 path.
- Training: 3200 steps, batch 16, LR 1e-5, WD 5e-4, layer decay 0.75, UVR init.
- Readout: 96 steps, batch 16, LR 5e-6; all reported metrics are readout, not base-only.
- No outer holdout, DEV, or TEST used.

## 2. Loss and unit tests

Keep L1 + labeled ARC. Disable the strong-view unlabeled ARC CE. Use the same weak-view
ARC confidence mask (`p_cutoff=0.95`, T=0.5, self-pairs excluded) to obtain the pseudo
direction, target detached. Apply:

```text
relu(-direction * (pred_strong_i - pred_strong_j)),  margin = 0
```

Normalization is the mean over the same valid-pair mask; the outer coefficient is the
same 0.2 ARC coefficient and the same unlabeled ratio 1.0. No margin/weight search.

Deterministic tests:

| Test | Result |
|---|---|
| Correct regression order | loss 0.0, active 0.0 |
| Reversed order | loss 0.8, active 1.0 |
| Swap i/j + target | loss invariant (0.8) |
| No valid pairs | loss 0.0, finite |
| Target gradient | weak target requires_grad = false |
| Reversed gradient | pushes predictions toward correct order |

Training signal: coverage rose 0.211 → 0.513; active fraction 0.025 → 0.066;
near-zero prediction difference = 0.0. The signal is valid but weak at the end of
training.

## 3. Three-arm results (seed0/fold0, 80 inner-val, readout)

| Arm | Macro-MAE | CCC | V MAE | A MAE | D MAE | Mid-60% MAE | Tail MAE | Rank acc |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| P1_v2 | **0.189408** | 0.414871 | 0.216495 | 0.193844 | 0.157885 | **0.100596** | 0.320004 | 0.7104 |
| P2_v2 | 0.199865 | **0.494627** | 0.214202 | 0.216206 | 0.169186 | 0.142808 | **0.280405** | 0.7135 |
| **P1U_m0** | 0.190616 | 0.422022 | **0.209788** | 0.196196 | 0.165863 | 0.104879 | 0.312256 | 0.7054 |

Deltas:

| Comparison | ΔMAE | Δmid-60% | Δtail |
|---|---:|---:|---:|
| P1U − P1 | **+0.001208** | +0.004283 | −0.007748 |
| P1U − P2 | **−0.009249** | −0.037929 | +0.031851 |

## 4. Decision

**`MITIGATION_ONLY`.**

- The candidate beats P2 by 0.00925 MAE, but **loses to P1 by 0.00121**.
- It improves V and tail relative to P1, but worsens A, D, mid-60% MAE and R².
- Output-rank coverage is present but the active loss fraction is only 2.5–19.4% during
  training and 6.6% at the end; no parameter search will be performed.
- The key comparison `候选 − P1` is positive, so this is not evidence of an independent
  unlabeled MAE gain.
- Stop this configuration. No margin/weight search, no formal 3-seed run.

Artifacts: `M1_C1_OUTPUT_RANK_PILOT.csv`, candidate `result.json`/`eval.json`/
`predictions.csv`, base/readout checkpoints on the host, and `causal_v2.log`.
