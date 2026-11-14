# M1-v2 decision record (pre-registered gates and outcome)

Status: **Phase A and the paired pilot are complete; formal 3×5 is running.**
This file records the gates before the formal OOF is read, then the outcome.

## 1. Gates fixed before formal

| Gate | Comparison | Pass condition |
|---|---|---|
| A1 local vs global | VRRC Local Intercept − global median on Q | local ≤ global − 0.0005 MAE on both smoke folds |
| A2 graph vs permutation | U–U graph − permuted graph on Q | graph ≤ permuted − 0.0005 on both folds |
| B1 pseudo-label gain | raw − off-U, 2-fold pilot | raw < off on both folds |
| B2 correction gain | direct − raw, 2-fold pilot | direct < raw on both folds |
| B3 graph gain | graph − direct, 2-fold pilot | graph < direct on both folds |
| C formal | 3 seeds × 5 folds, merged OOF | same sign in ≥2/3 seeds for the claim |

`0.0005` is a practical MAE threshold (roughly 0.3% of the 0.17 baseline); it
was chosen after Phase A, before Phase B, and is not tuned on formal OOF.

## 2. Phase A outcome

- A1: **FAIL.** Local intercept is worse than global median by +0.00084 (fold 0)
  and +0.00134 (fold 1). LOO residual locality on anchors is also worse than a
  global constant (+0.0006, +0.0057).
- A2: **FAIL.** Graph − permutation is +0.00017 (fold 0) and −0.00006 (fold 1);
  no consistent positive direction.
- The residual is not locally smooth even on labeled anchors. The graph has no
  signal to propagate.

## 3. Pilot outcome (seed 0, folds 0–1, 200 merged IDs)

| Comparison | Δ MAE | Both folds same sign | Gate |
|---|---:|---|---|
| raw − off | **−0.00691** | yes (−0.00725, −0.00657) | B1 PASS |
| direct − raw | +0.00126 | yes (+0.00068, +0.00185) | B2 FAIL |
| graph − raw | +0.00233 | yes (+0.00321, +0.00146) | B3 FAIL |
| graph − direct | +0.00107 | no (−0.00253, +0.00039) | — |
| perm − raw | +0.00079 | yes (+0.00035, +0.00122) | — |
| perm − direct | −0.00048 | yes (−0.00033, −0.00063) | permutation is better |
| perm − graph | −0.00155 | yes (−0.00286, −0.00024) | permutation is better |

The pilot establishes B1 and rejects B2/B3. The permutation control matching or
beating the real corrections is the decisive negative for the M1 hypothesis.

## 4. Formal outcome

### 4.1 Seed 0, five-fold merged OOF (complete)

| Arm | readout MAE | Δ vs R | Δ vs off | base MAE | Δ base vs off |
|---|---:|---:|---:|---:|---:|
| R | 0.185736 | 0 | +0.004365 | 0.187955 | +0.005433 |
| off | 0.181372 | −0.004365 | 0 | 0.182522 | 0 |
| raw | **0.177174** | −0.008562 | −0.004198 | 0.178810 | −0.003712 |
| direct | 0.177249 | −0.008488 | −0.004123 | **0.178023** | **−0.004500** |
| graph | 0.177825 | −0.007912 | −0.003547 | 0.178168 | −0.004354 |

The seed-0 five-fold run reproduces R exactly (0.185736). The attribution is:

- removing ARC (R → off): **−0.00436**;
- adding raw pseudo labels (off → raw): **−0.00420**;
- VRRC direct vs raw: **+0.000075** (tie);
- U–U graph vs raw: **+0.000651** (slightly worse).

**The correction gain exists at base but not after readout.** At base, direct and
graph beat raw by 0.00079 and 0.00064 respectively; after the 96-step real-label
readout, direct is tied with raw and graph is worse. The readout does not create
the raw gain (raw is already better at base), but it **erases the small
correction gain**. This is the "base/readout transfer" failure the plan asked us
to locate.

### 4.2 Full 3 seeds × 5 folds (60/60 units complete)

Merged 500-ID OOF per seed, fixed 96-step readout:

| Arm | seed 0 | seed 1 | seed 2 | mean | SD |
|---|---:|---:|---:|---:|---:|
| R | 0.185736 | 0.187227 | 0.186034 | **0.186333** | 0.000644 |
| off | 0.181372 | 0.182183 | 0.181622 | **0.181726** | 0.000339 |
| raw | 0.177174 | 0.179130 | 0.178085 | **0.178130** | 0.000799 |
| direct | 0.177249 | 0.179501 | 0.178516 | **0.178422** | 0.000922 |
| graph | 0.177825 | 0.179039 | 0.178892 | **0.178585** | 0.000541 |

Pre-readout base, same units:

| Arm | seed 0 | seed 1 | seed 2 | mean | SD |
|---|---:|---:|---:|---:|---:|
| R | 0.187955 | 0.189519 | 0.189550 | **0.189008** | 0.000744 |
| off | 0.182522 | 0.182065 | 0.182258 | **0.182282** | 0.000187 |
| raw | 0.178810 | 0.180748 | 0.178830 | **0.179463** | 0.000909 |
| direct | 0.178023 | 0.179499 | 0.178957 | **0.178826** | 0.000610 |
| graph | 0.178168 | 0.180855 | 0.178614 | **0.179213** | 0.001176 |

Paired deltas (negative = arm better):

| Comparison | s0 | s1 | s2 | mean |
|---|---:|---:|---:|---:|
| off − R (readout) | −0.004365 | −0.005044 | −0.004412 | **−0.004607** |
| raw − R (readout) | −0.008562 | −0.008097 | −0.007950 | **−0.008203** |
| direct − R (readout) | −0.008488 | −0.007726 | −0.007518 | −0.007910 |
| graph − R (readout) | −0.007912 | −0.008188 | −0.007142 | −0.007747 |
| raw − off (readout) | −0.004197 | −0.003053 | −0.003537 | **−0.003596** |
| direct − off (readout) | −0.004123 | −0.002682 | −0.003106 | −0.003304 |
| graph − off (readout) | −0.003547 | −0.003144 | −0.002730 | −0.003140 |
| raw − off (base) | −0.003712 | −0.001318 | −0.003428 | −0.002819 |
| direct − off (base) | −0.004500 | −0.002567 | −0.003300 | **−0.003455** |
| graph − off (base) | −0.004354 | −0.001210 | −0.003643 | −0.003069 |

**Attribution (readout, mean over 3 seeds):**

- removing ARC (R → off): **−0.00461**;
- adding raw pseudo labels (off → raw): **−0.00360**;
- VRRC direct vs raw: **+0.00029** (no gain);
- U–U graph vs raw: **+0.00046** (no gain).

**The readout reverses the correction ranking.** At base, direct is the best arm
(0.178826) and is 0.00064 better than raw (0.179463). After the 96-step
real-label readout, raw is best (0.178130) and direct is 0.00029 worse. The
correction does help the base model; the readout erases that small gain. This is
the transfer failure the plan asked to locate, and it is consistent across all
three seeds.

**Shape trade-off.** R keeps the best CCC (0.4825), SD ratio (0.777) and tail
MAE (0.2584). Raw keeps the best R² (0.2382) and mid-60% MAE (0.1027). The
pseudo arms are mid-range specialists, not replacements for ARC's tail/variance.

### 4.3 Asset note for the editing base

`off` is **L1 only, no labeled ARC**. `raw` adds only the unlabeled L1 term on
top of `off`. Therefore the 60-unit formal result answers **L1 + raw vs L1**,
not **P1_v2 + raw vs P1_v2**. A separate two-fold P1_v2 vs P1_v2+raw pilot is
required before the editing base is selected (the user's fallback rule).

## 5. What can and cannot be claimed

If formal confirms the pilot:

**Can claim**

- Fixed continuous pseudo-target regression is a strong semi-supervised baseline
  for low-label 3D VAD: it beats the frozen RankUp-3D ARC baseline and the
  no-UVR-unlabeled closed arm in a matched 400/100 OOF protocol.
- VRRC Local Intercept and U–U residual propagation do **not** add value on top
  of raw pseudo-labels; a permutation control matches or beats them.
- The gain is in the middle range (mid-60% MAE), while ARC keeps a better tail
  and higher CCC/SD. The two mechanisms are shape-complementary.

**Cannot claim**

- That local residual structure exists in this label budget / encoder.
- That the U–U graph is a useful training signal at `k_UU=10`, `beta=0.25`.
- That M1-v2 is a new method superior to ordinary pseudo-label regression.

## 6. Next options (not run here)

1. Combine the raw-pseudo middle-range gain with ARC's tail/variance: a
   two-head or loss-mixing arm, evaluated on the same 3×5 OOF.
2. Replace the residual target with an uncertainty-weighted pseudo target (M2),
   now that the point-target null is established.
3. If a graph is to be retried, change the object being smoothed (e.g. per-dim
   residual quantiles or ranks) and pre-register a different edge definition;
   do not re-tune `k_UU/beta` on the same OOF.
