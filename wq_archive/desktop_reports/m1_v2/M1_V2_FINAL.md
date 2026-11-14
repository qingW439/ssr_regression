# M1-v2 final report

Date: 2026-11-14. Host: `connect.westc.seetacloud.com:24569`
(`/root/autodl-tmp/rankup_project`, RTX 4090 24 GB).

## 0. Resume status (formal batch)

- Scheduler PID 42402, log `/root/autodl-tmp/rankup_project/m1_v2_runs/m1_formal.log`.
- Setsid watchdog PID 51808, log `/root/autodl-tmp/rankup_project/m1_v2_runs/resume_watch.log`.
- The batch was **not** restarted. At the 19:25 snapshot it had 40/60 valid units
  (the earlier 29/60 was stale); the last-started `off seed2 fold0` was already
  valid (`base 0.191635`, `readout 0.185925`).
- The watchdog waited for the scheduler, found no missing units at 20:12:10, and
  exited. Final state: **60/60 units**, 4 arms × 3 seeds × 5 folds.
- Same-ID audit: 60 units checked, 0 errors; each seed's OOF union is 500 IDs,
  labels match `train_lb.parquet`, no Dev overlap, all predictions finite.

## 1. off / raw recipe (verified in code)

`m1_v2/train_m1.py`:

- `off`: `RobertaVADRegressor` (no ARC head), `loss = F.l1_loss(model(x), y)`.
  There is no labeled ARC v2 and no ARC parameter anywhere in the arm.
- `raw`: identical model, data, seed, steps, and readout; the only addition is
  `loss = loss_sup + 0.25 * F.l1_loss(model(u), target_raw[u])`.
- Therefore `raw − off` isolates the unlabeled continuous regression term.

**Important limitation:** `off` is **L1-only**, not P1_v2. The 60-unit formal
answers **L1 + raw vs L1**, not **P1_v2 + raw vs P1_v2**. A separate P1_v2 vs
P1_v2+raw two-fold pilot is required before the editing base is chosen.

Reproduction note: the `off` arm scores 0.181726 versus the frozen S reference
0.180800 (+0.00093). This is a readout-path difference (the official readout also
runs a masked-U forward that advances dropout RNG); the M1 arms are compared to
this matched `off`, and the R comparison uses the frozen 45/45 baseline. No
result is selected on this gap.

## 2. Formal 3 × 5 OOF (same-ID merged, fixed readout)

| Arm | seed 0 | seed 1 | seed 2 | mean | SD |
|---|---:|---:|---:|---:|---:|
| R (frozen RankUp-3D v2) | 0.185736 | 0.187227 | 0.186034 | **0.186333** | 0.000644 |
| off (L1 only) | 0.181372 | 0.182183 | 0.181622 | **0.181726** | 0.000339 |
| raw | 0.177174 | 0.179130 | 0.178085 | **0.178130** | 0.000799 |
| direct (VRRC Local Intercept) | 0.177249 | 0.179501 | 0.178516 | 0.178422 | 0.000922 |
| graph (U–U propagation) | 0.177825 | 0.179039 | 0.178892 | 0.178585 | 0.000541 |

Paired deltas (negative = arm better), all 500 IDs per seed:

| Comparison | s0 | s1 | s2 | mean |
|---|---:|---:|---:|---:|
| off − R | −0.004365 | −0.005044 | −0.004412 | −0.004607 |
| raw − R | −0.008562 | −0.008097 | −0.007950 | **−0.008203** |
| direct − R | −0.008488 | −0.007726 | −0.007518 | −0.007910 |
| graph − R | −0.007912 | −0.008188 | −0.007142 | −0.007747 |
| raw − off | −0.004197 | −0.003053 | −0.003537 | **−0.003596** |
| direct − off | −0.004123 | −0.002682 | −0.003106 | −0.003304 |
| graph − off | −0.003547 | −0.003144 | −0.002730 | −0.003140 |

Attribution: removing ARC (R → off) = −0.00461; adding raw pseudo labels
(off → raw) = −0.00360; direct vs raw = +0.00029; graph vs raw = +0.00046.
The pseudo-label gain is real but less than half of the total win over R.

Secondary metrics (mean over seeds):

| Arm | CCC | R² | SD ratio | mid-60% MAE | tail MAE | V | A | D |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| R | **0.4825** | 0.1772 | **0.777** | 0.1301 | **0.2584** | 0.1974 | 0.1948 | 0.1669 |
| off | 0.4241 | 0.2182 | 0.610 | 0.1111 | 0.2796 | 0.1976 | 0.1881 | 0.1595 |
| raw | 0.4184 | **0.2382** | 0.571 | **0.1027** | 0.2815 | 0.1937 | 0.1846 | 0.1561 |
| direct | 0.4219 | 0.2354 | 0.583 | 0.1044 | 0.2797 | 0.1925 | 0.1860 | 0.1567 |
| graph | 0.4217 | 0.2379 | 0.578 | 0.1040 | 0.2802 | 0.1939 | 0.1854 | 0.1564 |

R keeps the tail/CCC/variance; raw keeps the middle and R². The mechanisms are
shape-complementary, not substitutes.

## 3. Base vs fixed readout: where the correction gain is lost

Pre-readout base, same units:

| Arm | mean base | Δ vs off |
|---|---:|---:|
| R | 0.189008 | +0.006726 |
| off | 0.182282 | 0 |
| raw | 0.179463 | −0.002819 |
| direct | **0.178826** | **−0.003455** |
| graph | 0.179213 | −0.003069 |

At base, **direct is the best arm** (0.00064 better than raw). After the 96-step
real-label readout, raw is best and direct is 0.00029 worse. The readout
improves raw by 0.00133 but direct by only 0.00040. This is the transfer failure
the plan asked to locate: the correction helps the base model, and the real-label
readout erases that gain. The reversal is consistent across all three seeds.

## 4. ARC failure localization (seed 0, fold 0, 80 held-out labels)

The original v2 P2 checkpoint was missing, so P2_v2 was retrained
(`readout 0.201303`, historical 0.199865). The ARC head was replayed on all
3,160 labeled pairs from the 80 inner-validation samples (conf ≥ 0.95 =
selected, matching training).

| Dim | pairs | selected | ARC acc (all) | ARC acc (selected) | high-conf error | P1 reg-dir | P2 reg-dir |
|---|---:|---:|---:|---:|---:|---:|---:|
| V | 2911 | 2709 | 0.766 | 0.783 | 0.217 | 0.763 | 0.758 |
| A | 2872 | 2647 | 0.654 | 0.665 | 0.335 | 0.656 | 0.648 |
| D | 2833 | 2582 | 0.626 | 0.636 | 0.364 | 0.631 | 0.634 |
| all | 8616 | 7938 | 0.682 | 0.695 | **0.305** | 0.684 | 0.680 |

By absolute true V/A/D difference:

| Dim | ≤0.05 | 0.05–0.1 | 0.1–0.2 | >0.2 |
|---|---:|---:|---:|---:|
| V ARC acc | 0.609 | 0.739 | 0.828 | **0.954** |
| V high-conf err | 0.380 | 0.248 | 0.158 | 0.035 |
| A ARC acc | 0.556 | 0.675 | 0.745 | 0.802 |
| A high-conf err | **0.442** | 0.314 | 0.230 | 0.195 |
| D ARC acc | 0.529 | 0.615 | 0.807 | 0.930 |
| D high-conf err | **0.471** | 0.372 | 0.178 | 0.060 |

The pseudo-direction is close to chance on small true differences (A/D 53–56%),
where the regression loss spends most of its mass, and high-confidence errors are
44–47% there. The regression output direction tracks the ARC direction almost
one-for-one (P1/P2 reg-dir ≈ ARC acc), so the regression head inherits the
ranking error. P2 is worse than P1 on the 80-label MAE in every dimension
(V 0.2184 vs 0.2134, A 0.2165 vs 0.1964, D 0.1690 vs 0.1638).

**Localization:** the ARC failure is concentrated in near-tie pairs and in A/D;
V is the least affected. This is consistent with the earlier P2 over-dispersion
and mid-range MAE loss.

## 5. V-edit data and frozen P1_v2 probe

First rule-based batch: 69 pairs from the training U pool, one evaluative
expression per pair, source_id preserved, no A/D labels invented. Types:
attributive 36, explicit 24, negation-inserted 3, litotes 4, negation-removed 2;
direction split 54 down / 15 up.

Frozen P1_v2 (retrained seed0 fold0, readout MAE 0.191186, historical 0.189408)
on the 69 pairs:

| Type | n | direction acc | signed margin | hinge rate | mean |ΔV| |
|---|---:|---:|---:|---:|---:|
| attributive | 36 | 0.972 | 0.0737 | 0.111 | 0.0737 |
| explicit | 24 | 0.958 | 0.0753 | 0.125 | 0.0753 |
| negation inserted | 3 | 1.000 | 0.0541 | 0.000 | 0.0541 |
| negation litotes | 4 | 1.000 | 0.0426 | 0.250 | 0.0426 |
| negation removed | 2 | 1.000 | 0.0143 | 0.000 | 0.0143 |
| **overall** | **69** | **0.971** | **0.0699** | **0.116** | **0.0699** |

`margin_v = 0.1 × IQR(V_norm) = 0.0085` normalized (0.034 on [1,5]).
Only 2/69 pairs have the wrong direction (an idiom "sad truth" and a
negation-scope "whether ... honest or a deceiver"). **P1 already knows these
edits.** Training on this batch would put a near-zero gradient on 88% of pairs
and cannot test the edit branch. The batch is therefore **not frozen** for
training; the gate "P1 has reproducible errors on the edit type" is not met.

## 6. Direction switch (implemented, unit-tested, not trained)

`m1_v2/edit_loss.py`:

```
delta = V_edit - V_original
edit_loss = mean(relu(margin_v - direction * delta))
```

- `direction = +1/-1`; `margin_v = 0.1 × IQR(V_norm)` of the training fold.
- `edit_weight = 0.1`; original and edited go through the same head; only V gets
  the direction term; A/D keep the ordinary VAD supervision.
- Checks pass:
  1. correct direction with gap ≥ margin → loss 0;
  2. reversed direction → positive;
  3. swap order + flip direction → identical;
  4. edit weight 0 → base loss unchanged.
- The edit pair loader / paired trainer is **not run**, because §5 fails the data
  gate. Running `edit_off/edit_on` on 97%-correct edits would not identify a
  causal effect.

## 7. Decision and next concrete change

**What is established**

1. The 3×5 formal is complete and reproducible (R exactly 0.186333).
2. Ordinary continuous pseudo-label regression gives a real, seed-consistent
   gain over the L1 closed arm: **−0.00360** readout, 283/500 wins.
3. VRRC Local Intercept and U–U propagation add no readout gain (−0.00029 and
   −0.00046 vs raw); they are useful only at base, and the fixed readout erases
   the difference. The permutation control (pilot) matches them.
4. ARC fails on near-tie pairs (A/D 53–56% pseudo-direction, 44–47%
   high-confidence error); V is comparatively safe.
5. The first V-edit batch is too easy for P1_v2 (97.1% direction accuracy,
   11.6% hinge activation).

**Next concrete change (one item)**

Replace the easy adjective-swap edits with **hard edits that target the
localized P1_v2 failure region**: negation scope, concession/contrast where the
other clause controls V, idioms, and implicit evaluation with no polar adjective.
Accept a batch only when the frozen P1_v2 probe shows **60–75% direction
accuracy and ≥30% hinge activation**; then run the P1_v2 vs P1_v2+raw two-fold
base-selection pilot, and only after that the matched `edit_off/edit_on` pilot.

For the ARC line, the diagnosis gives a second concrete change: **down-weight or
exclude near-tie pairs (|ΔV| < 0.05) from the unlabeled ranking objective**, or
make the margin uncertainty-aware. That is the mechanism the data now supports.

## 8. Artifacts

- Formal: `m1_v2_assets/formal_readout.json`, `formal_base.json`,
  `m1_v2_runs/m1/{arm}_s{seed}_f{fold}/`.
- ARC: `m1_v2_assets/arc_diag_s0_f0.json`, `arc_pairs_s0_f0.csv`,
  `causal_v2_retrain/seed0_{P1,P2}_fold0/`.
- Edits: `m1_v2_assets/v_edits_first100.csv`,
  `v_edit_probe_p1v2.csv`, `v_edit_probe_p1v2.json`.
- Loss: `m1_v2/edit_loss.py`.
- Phase A: `M1_V2_PHASE_A.md`; audit: `M1_V2_ASSET_AUDIT.md`; pilot:
  `M1_V2_PILOT.md`; decision: `M1_V2_DECISION.md`.
