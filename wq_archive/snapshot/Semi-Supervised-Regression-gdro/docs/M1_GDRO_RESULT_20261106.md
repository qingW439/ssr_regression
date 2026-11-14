# UG-DRO (RESEARCH_0018) result: NO-GO at Gate 0

**Date:** 2026-11-06 (Asia/Shanghai)
**Candidate:** UG-DRO — Unlabeled-Group Distributionally Robust Optimization
**Worktree:** `/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-gdro`
**Branch:** `m1/gdro` (from `8cd2a34`)
**Prereg:** `docs/M1_GDRO_PREREG_20261106.md`, sha256
`d3fce3cf75e1e9f7bf035ce5503565842d5f379fab990a4260185235b456b3d0`
**Status:** **NO-GO** (frozen Gate 0 failed; no DRO arm was trained)

## 0. One-line result

The label-free cluster gate passed, and the matched pure-supervision control
reproduced the frozen component-1 baseline, but the frozen **G0.5 DRO-sanity
check failed**: after the prescribed 30-step dry run of the q update,
`max(q)·G = 1.0016`, below the required `1.05`. Per the pre-registration, the
candidate stops here; the `dro` and `rand` arms were **not** trained, and no
seed/fold expansion or tuning was performed.

## 1. Gate 0

### 1.1 Clusters (G0.1–G0.3): PASS

Frozen SimCSE features of the 6,657 three-seed unlabeled intersection were
L2-normalized and clustered with `KMeans(n_clusters=8, n_init=20,
random_state=20261106)`. All cluster coverage checks passed.

| group | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| labelled fit n | 40 | 63 | 69 | 59 | 53 | 28 | 46 | 42 |
| unlabeled n | 623 | 910 | 1150 | 1032 | 966 | 563 | 719 | 694 |

- corpus: 6,657 unlabeled, ids sha256 `b079749f…`; 400 fit / 100 holdout;
- features: finite, mean L2 norm 1.0, feature sha256 `bcaf1a25…`;
- label isolation: Gate 0 read only `id`/`text` columns; no VAD labels, no
  holdout text, no DEV/TEST.

### 1.2 Matched control

The `ctrl` arm used the same architecture, initialization, data order, 1,600
base steps and 96-step pure-supervision readout as the component-1 baseline.
It reproduced the frozen `simcse_e0/seed0_fold0/sup96` reference closely:

| metric | this ctrl (Raw) | frozen ctrl (Raw) | this ctrl (VRR) | frozen ctrl (VRR) |
|---|---:|---:|---:|---:|
| Macro-MAE | 0.151081 | 0.151035 | 0.151578 | 0.151142 |
| Macro-Pearson | 0.591415 | 0.592999 | 0.595779 | 0.601887 |
| Macro-CCC | 0.494955 | 0.498411 | 0.527993 | 0.531544 |
| Macro-R² | 0.351940 | 0.346917 | 0.364644 | 0.359874 |
| SD ratio | 0.541382 | 0.550725 | 0.607181 | 0.609854 |

The small differences are attributable to the deliberately simplified readout
loop (the historical `train_oof_fold.py` still runs the teacher/unlabeled
forwards at `lambda_u=0`, which advances the dropout RNG). The in-process
`ctrl` arm is the matched control for this pilot; the historical reference is
reported as a reproduction check.

Per-dimension Raw control:

| dim | MAE | Pearson | CCC | R² | SD ratio |
|---|---:|---:|---:|---:|---:|
| V | 0.18303 | 0.78543 | 0.70570 | 0.58766 | 0.62942 |
| A | 0.13117 | 0.50242 | 0.43039 | 0.24844 | 0.56515 |
| D | 0.13904 | 0.48640 | 0.34877 | 0.21972 | 0.42958 |

### 1.3 G0.4 group-loss signal: PASS

Using the trained `ctrl` model's in-sample predictions on the 400 fit
sentences, the per-group mean L1 spread was **0.001881**, above the frozen
0.0005 threshold. Group losses ranged from 0.005199 (group 5) to 0.007080
(group 6). There is a real group-loss signal to reweight.

### 1.4 G0.5 DRO sanity: FAIL

The frozen rule required a 30-step q-update dry run to produce
`max(q)·G > 1.05`. With the frozen `η = 0.05` and the observed group-loss
scale, the update is:

```
q_g ∝ exp(η · e_g),  e_g ∈ [0.0052, 0.0071]
```

The per-step log-ratio spread is at most `η · 0.001881 ≈ 9.4e-5`; after 30
steps the maximum possible log-ratio is about `0.0028`, i.e.
`max(q)·G ≲ 1.0028`. The observed value was **1.001601**. The q vector is
finite, inside the clamp, and directionally non-uniform (group 6 and group 0
up, group 5 down), but it does not reach the frozen 1.05 magnitude. The 1.05
threshold is inconsistent with the chosen `η` and the observed loss scale; it
would require roughly 500–1,600 steps, or a much larger `η`, to reach 1.05.

The pre-registration is frozen and thresholds cannot be changed after seeing
results. Therefore the candidate is **NO-GO**. I did not reinterpret the gate
as "non-uniform only", did not raise `η`, and did not train the DRO arms.

## 2. What was not run

- `dro` arm: not trained.
- `rand` (random-group negative control): not trained.
- No seeds 1/2, no other folds, no five-fold OOF.
- No K, η, learning-rate, step-count or loss-scale scan.
- No DEV/TEST read; no holdout labels used in training or clustering.

## 3. Mechanism reading

The cluster structure is usable: 8 groups with 28–69 labelled fit sentences
each, and a group-loss spread of 0.00188. The DRO update itself is
mathematically sound but very slow at `η = 0.05` on this loss scale. The
Gate-0 failure is a **pre-registration calibration error**, not evidence that
group DRO is ineffective. The correct next step is not to rerun UG-DRO with a
larger η under this frozen record; it would require a new, separately
pre-registered candidate with a sanity check calibrated to the actual update
scale (or a functional check such as finite/non-uniform/in-clamp, without an
arbitrary 5% magnitude).

## 4. Artifacts

- Prereg: `docs/M1_GDRO_PREREG_20261106.md`
- Clusters: `outputs/gdro/clusters/clusters.npz`
- Cluster gate: `outputs/gdro/clusters/gate0.json`
- Full Gate 0: `outputs/gdro/gate0_full.json`
- Control diagnostics: `outputs/gdro/seed0_fold0/ctrl/ctrl_diagnostics.json`
- Control predictions: `outputs/gdro/seed0_fold0/ctrl/oof_predictions.parquet`
- Control stats/config: `outputs/gdro/seed0_fold0/ctrl/train_stats.json`,
  `.../run_config.json`, `.../label_isolation.json`
- Training log: `outputs/gdro/logs/train_ctrl.log`
- Failed first launch (pre-training validation only):
  `outputs/gdro/logs/train_ctrl_attempt1.log`
- Run history: `/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-comp2/outputs/auto_search/run_history.jsonl`

## 5. Final judgment

`UG-DRO = NO-GO` under the frozen Gate-0 protocol. No claim is made that the
underlying idea is ineffective; the experiment stopped before the DRO arms, so
the only empirical result is a usable cluster structure, a reproduced matched
control, and a miscalibrated sanity threshold that must be fixed in a future
pre-registration rather than patched here.
