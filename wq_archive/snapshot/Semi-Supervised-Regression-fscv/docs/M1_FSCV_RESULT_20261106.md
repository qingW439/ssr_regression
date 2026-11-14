# M1 FSCV (Frequency-Structured Contrastive Views) — seed0/fold0 result: NO-GO

**Run: RESEARCH_0017, 2026-11-06. Prereg: `docs/M1_FSCV_PREREG_20261106.md` (sha256
`ac1aa6cd...`, commit `4788c4e`, frozen before any FSCV training).**
**Worktree: `/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-fscv`, branch
`m1/fscv`, from `8cd2a34`. No historical model, baseline, prediction or checkpoint was
overwritten. No DEV/TEST read.**

## 0. Decision

**FSCV = NO-GO at the frozen seed0/fold0 Gate 1.** The function-word-masked contrastive
initialisation (`fw`) reduced holdout Macro-MAE by only **0.000525** (rule: ≤ −0.0020,
paired 95% CI [−0.00782, +0.00661] crosses 0) and reduced Macro-CCC by **0.01826**
(rule: ≥ +0.0050). Per-dimension SD ratio dropped by 0.0354 on average (rule: ≤ 0.03),
so the candidate also compressed the prediction distribution. P1, P2 and P5 failed;
P3 (specificity vs content-word control) and P4 (no R² collapse) passed.

Per the pre-registration: no seeds 1/2, no five-fold, no mask-rate/lr/epoch/temperature
scan, no post-hoc threshold change.

## 1. Gate 0 (offline, PASS)

Gate 0 used only the 400 fold0 training labels with an inner 5-fold split; the 100
holdout labels/texts were not used.

| Check | Result |
|---|---|
| G0.1 corpus integrity | 6657 ids, ids sha256 `b079749f...`, function-token coverage **0.3725** (range 0.35–0.75) |
| G0.2 view fidelity | SimCSE cosine(full, fw-masked) **0.98856**; cosine(full, cw-masked) **0.94970**; masked fraction 0.0914 / 0.0916 |
| G0.3 affect preservation | inner-CV ridge mean abs ΔVAD: fw **0.00362**, cw **0.00790** (fw < cw, fw ≤ 0.08) |
| G0.4 probe sanity | inner-CV kNN Macro-MAE: simcse 0.04768, fw **0.04706**, cw 0.04684; fw within +0.010 of simcse |
| G0.5 isolation | no holdout/DEV/TEST; no labels in pretraining or mask construction |

The manipulation worked: function-word removal changed the frozen SimCSE representation
much less than content-word removal, and changed the inner-CV ridge VAD prediction much
less. The content-word control was slightly *better* on the inner-CV kNN probe, already a
warning that the frozen-probe ordering would not necessarily survive supervised fitting.

## 2. Pilot (seed0/fold0, n=100 holdout; Student Raw primary)

Both new arms started from their own FSCV encoder and used the identical 1600-step L1
base (lr 1e-4, bs 64, seed 31000) and 96-step pure-supervision readout (lr 5e-6, bs 16,
seed 17000). `ctrl` is the frozen component-1 SimCSE seed0/fold0 1600+96 baseline
(base sha256 `43db126e...`).

| Arm | Init | Raw MAE | Raw Pearson | Raw CCC | Raw R² | Raw SD ratio |
|---|---|---:|---:|---:|---:|---:|
| `ctrl` | SimCSE | 0.15104 | 0.5930 | **0.4984** | **0.3469** | **0.5507** |
| `fw` | FSCV-function | **0.15051** | 0.5927 | 0.4802 | 0.3361 | 0.5153 |
| `cw` | FSCV-content (negative) | 0.15374 | 0.5618 | 0.4585 | 0.3090 | 0.5200 |

Student Final (VRR, reported only; cannot rescue Raw):

| Arm | Final MAE | Final CCC | Final R² | Final SD ratio |
|---|---:|---:|---:|---:|
| `ctrl` | **0.15114** | **0.5315** | **0.3599** | **0.6099** |
| `fw` | 0.15197 | 0.5073 | 0.3413 | 0.5801 |
| `cw` | 0.15461 | 0.4887 | 0.3149 | 0.5870 |

Paired bootstrap (B=10000, 100 holdout samples, fixed seed 20261106):

| Contrast (Raw) | ΔMAE [95% CI] | ΔCCC [95% CI] | ΔR² | ΔPearson |
|---|---:|---:|---:|---:|
| fw − ctrl | **−0.000525** [−0.007817, +0.006615] | **−0.018256** [−0.048282, +0.012160] | −0.010840 | −0.000281 |
| cw − ctrl | +0.002706 [−0.003119, +0.008574] | −0.039943 [−0.072248, −0.007674] | −0.037944 | −0.031226 |
| fw − cw | −0.003231 [−0.009484, +0.002765] | +0.021687 [−0.015801, +0.058600] | +0.027096 | +0.030944 |

Per-dimension Raw metrics:

| Arm | V MAE / CCC / R² / SD | A MAE / CCC / R² / SD | D MAE / CCC / R² / SD |
|---|---|---|---|
| ctrl | 0.1848 / 0.6861 / 0.5674 / 0.6085 | 0.1328 / 0.4354 / 0.2360 / 0.5940 | 0.1355 / 0.3737 / 0.2373 / 0.4497 |
| fw | 0.1789 / 0.6604 / 0.5546 / 0.5577 | 0.1346 / 0.4153 / 0.2417 / 0.5275 | 0.1380 / 0.3647 / 0.2119 / 0.4609 |
| cw | 0.1828 / 0.6443 / 0.5234 / 0.5829 | 0.1371 / 0.3970 / 0.2183 / 0.5431 | 0.1413 / 0.3341 / 0.1853 / 0.4340 |

## 3. Frozen Gate-1 checks

| Check | Requirement | Measured | Pass |
|---|---|---|---|
| P1 | fw−ctrl ΔMAE ≤ −0.0020 and CI upper < 0 | −0.000525, CI upper +0.006615 | ✗ |
| P2 | fw−ctrl ΔCCC ≥ +0.0050 and CI lower > 0 | −0.018256, CI lower −0.048282 | ✗ |
| P3 | fw−cw ΔMAE ≤ −0.0010 or ΔCCC ≥ +0.0030 | −0.003231 / +0.021687 | ✓ |
| P4 | no fw per-dim R² < −0.10 | min 0.2119 | ✓ |
| P5 | no fw per-dim SD-ratio drop > 0.03 vs ctrl | V −0.0508, A −0.0665, D +0.0112; macro −0.0354 | ✗ |

`gate1_pass = false`.

## 4. Mechanism reading

1. **The function-word view is too easy to be informative.** The contrastive training
   loss was already 0.0054 at step 25 and 0.0001 by step 100; the full-vs-function-masked
   SimCSE cosine was 0.9886. The new encoder stayed very close to the SimCSE/raw
   representation, so the label-free initialisation added almost no new information.
   This is the same saturation seen in JSR (SimCSE InfoNCE gradient ratio 0.0025).
2. **The content-word negative control is worse, so the view specificity is real but
   insufficient.** fw beats cw by 0.0032 MAE and 0.0217 CCC (P3), which shows that
   preserving content words matters. But both are worse than the standard SimCSE control
   on CCC, and fw loses 0.0183 CCC and 0.0354 SD ratio. A view that is *less* destructive
   than content masking is not automatically *better* than dropout SimCSE.
3. **A frozen-probe improvement did not transfer.** Gate 0's inner-CV kNN probe ranked
   cw slightly best, yet cw was clearly worst after supervised fitting. This is another
   instance of the project-wide finding that frozen-feature readability does not predict
   the optimisation-conditioning benefit of an initialisation.
4. **No basis to extend.** The point estimate for MAE is in the right direction but is
   ~4× smaller than the pre-registered δ=0.002 and statistically indistinguishable from
   zero; CCC moves the wrong way. Running seeds 1/2 or five folds would be a search for
   noise, and tuning the mask rate/epoch/lr after this result is forbidden by the
   preregistration.

## 5. Relation to prior failures (why this is not a duplicate)

FSCV is a **label-free initialisation** candidate, not a supervised-time regulariser:
it changes only the positive view of the SimCSE pretraining (function-word-only masking)
and then runs the unchanged 1600+96 supervised recipe. It is not ASC (adjacent-sentence
positives), not JSR (continued SimCSE during supervised fitting), not UFA (representation
anchor during fitting), not APA (paraphrase augmentation of labelled text), not
DAPT/AMTM (MLM), not VCC/AMCR/NCC (VAD-conditioned or graph contrastive), and not any
pseudo-label/ranking/lexicon route. The result adds a clean negative: **structured
function-word masking of an already saturated SimCSE objective does not produce a better
VAD initialisation.**

## 6. Assets

- Prereg: `/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-fscv/docs/M1_FSCV_PREREG_20261106.md` (sha256 `ac1aa6cd616dc0d57e90e9e8e349349421354ae3cfe49d47460701c497922ca4`)
- Gate 0: `outputs/fscv/gate0/gate0.json`, `outputs/fscv/gate0/view_stats.json`
- Encoders: `outputs/fscv/encoders/fw/model.safetensors` (sha256 `60d55c5e...`), `outputs/fscv/encoders/cw/model.safetensors` (sha256 `6f2076db...`)
- Pilot predictions: `outputs/fscv/seed0_fold0/{fw,cw}/sup96/oof_predictions.parquet`
- Summary: `outputs/fscv/seed0_fold0/fscv_summary.json`
- Logs: `outputs/fscv/logs/{pretrain_fw,pretrain_cw,gate0,train_fw,readout_fw,train_cw,readout_cw,summarize}.log`
- Base checkpoints: hashed then deleted to respect the 2.0 GB free disk:
  fw `4347b2c49cd31e2c7d8840f4b081318370ec4697e73b5e918aebdca0ab77f9e3`,
  cw `c20fd14ae1498899a28cb51264f79ba6ecd19076279f1d93e9042cb596c89200`.
  No historical checkpoint was touched.
- History: `/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-comp2/outputs/auto_search/run_history.jsonl` (append-only)

## 7. Stop state

`FSCV = NO-GO`. No seeds 1/2, no five-fold, no tuning. M1 remains incomplete.
