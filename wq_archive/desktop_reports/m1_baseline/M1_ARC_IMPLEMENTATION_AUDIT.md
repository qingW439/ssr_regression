# M1_ARC_IMPLEMENTATION_AUDIT

Phase 5, Task 1. Status: **implementation error found**
Conclusion: `RankUp-3D-adapted-v1` is not a faithful ARC implementation. Its labeled ARC
loss never constructs pair logits; it broadcasts the per-sample logits against the pair
target matrix. The frozen R/R_full results were trained with this bug and are **not**
valid RankUp-3D baselines.

## 1. Official RankUp code

Official `RankUp_Net.compute_rank_logits`:

```python
logits_mat = logits.unsqueeze(0) - logits.unsqueeze(1)   # [B,B,2]
targets_mat = (1 + sign(targets.unsqueeze(0) - targets.unsqueeze(1))) / 2
```

It builds an explicit pairwise matrix. The class-0 target indicates the relative order,
and the CE is applied to `logits_mat` (shape `[B*B, 2]`).

## 2. Project v1 code

`train_rankup_official.py` and `train_causal_pilot.py`:

```python
def soft_rank_loss(logits, targets):       # logits [B,3,2]
    diff = targets[:, None, :] - targets[None, :, :]  # [B,B,3]
    p0 = 0.5 * (1 + sign(diff))
    logp = log_softmax(logits, dim=-1)     # [B,3,2]
    loss = -(p0 * logp[...,0] + (1-p0) * logp[...,1])
```

`p0` is `[B,B,3]`, `logp` is `[B,3,2]`; broadcasting produces `[B,B,3]`. The loss
never computes `logits_i - logits_j`. It compares each sample’s own logits to the
pair-target matrix. This is not RankUp ARC.

The **unlabeled** path is different: it correctly builds `wp = weak.unsqueeze(1) -
weak.unsqueeze(0)` and `sp = strong.unsqueeze(1) - strong.unsqueeze(0)`. So the bug is
specifically in the labeled ARC loss, not the unlabeled pair construction.

## 3. Deterministic unit tests

CPU test with 3 samples, V/A/D, scores `[2,1,0]` for correct order and `[-2,-1,0]` for
reversed:

| Test | Result |
|---|---|
| Correct-order logits, fixed pair loss | **0.0907** |
| Reversed logits, fixed pair loss | **2.7573** |
| Correct-order logits, v1 broken loss | **1.9461** |
| Reversed logits, v1 broken loss | **0.6127** |
| Correct-order accuracy | **1.0** |
| Reversed accuracy | **0.0** |
| Swap samples + labels, fixed loss | 0.0907 (invariant) |
| Tie targets, fixed loss | 1.4240 (CE at 0.5) |
| Unlabeled path loss / coverage | 0.0181 / 0.222 |

The v1 broken loss **prefers the reversed logits** (0.613 < 1.946). That fully explains
the measured rank accuracy of 0.387/0.370 below chance.

## 4. Pair statistics

For the 320 inner-train rows:

- total pairs per dimension: 102,080;
- non-tie pairs: 45,273–47,909;
- tie rate: 6.1%–11.3%;
- V has a strong positive/negative imbalance (positive 4,185–4,948 vs negative 41,930–
  42,356); A and D are less imbalanced.

Self-pairs are masked by `eye`; ties use `p0=0.5`; invalid pairs are not explicitly
filtered beyond self-pairs. In the fixed loss this is correct. In v1, the broadcast makes
the tie/self-pair handling meaningless for the pair objective.

## 5. Rank accuracy and metric code

`rank_acc` code itself is correct on synthetic logits (1.0 / 0.0). The problem is the
training loss, not the accuracy formula.

v1 reported rank accuracy:

| Arm | Rank accuracy | Margin |
|---|---:|---:|
| P1 | 0.387 ± 0.022 | 1.28 |
| P2 | 0.370 ± 0.022 | 2.86 |

These are below chance; they are consistent with the v1 loss preferring reversed logits.
The P1/P2 checkpoints did **not** save the ARC head, so the v1 rank accuracy cannot be
recomputed independently from those checkpoints. v2 saves the ARC head.

## 6. Gradient recheck

All values on the shared encoder parameters, before clipping, including the loss weights
as used:

| Arm | L1 mean | ARC mean | Ratio of means | Mean per-step ratio | Median per-step ratio | Cosine |
|---|---:|---:|---:|---:|---:|---:|
| P1 | 1.7215 | 2.9372 | **1.706** | **2.795** | 2.292 | 0.081 |
| P2 | 1.8271 | 10.4002 | **5.692** | **10.252** | 5.932 | 0.013 |

The previously reported 2.80 and 10.25 are **mean per-step ratios**, not ratio of means.
`2.94/1.72 = 1.71`, `10.40/1.83 = 5.69`; the difference is due to high-ratio steps
dominating the unweighted mean. This is now explicit; gradient dominance is a clue, not
a causal proof.

## 7. Token masking

The strong view is random 15% token masking. No semantic preservation test was run for
negation/intensifiers; this is `INSUFFICIENT_EVIDENCE`. It is not the primary failure
because the labeled loss is already mathematically wrong. It remains a secondary risk
for v2.

## 8. Decision

This is **Branch B: training implementation error**.

- Frozen v1 R/R_full results are retained but marked **invalid as RankUp-3D baselines**.
- Create `RankUp-3D-adapted-v2` with explicit pair logits.
- Re-run affected R/R_full arms under the frozen protocol.
- Re-run P1/P2 diagnostics with v2; do not mix v1/v2.
- No C1 module until v2 is validated.
