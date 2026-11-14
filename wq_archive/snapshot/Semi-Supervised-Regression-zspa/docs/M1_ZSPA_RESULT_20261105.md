# RESEARCH_0010 ZSPA result: NO-GO (2026-11-05)

## 0. Decision

**ZSPA (Zero-Shot Profile Augmentation) = NO-GO.** The label-free zero-shot
adjective profile carries substantial *linear* information on the 400 training
labels (Gate 0 passed strongly), but injecting it as a learned side branch into
the matched 96-step UVR-SimCSE readout degraded Student Raw on every decision
metric, and the real branch was worse than its own row-permuted negative control.
Per the frozen stop rule, no seeds 1/2 and no five-fold were run, and no
side-lr / PCA-k / alpha / word-list / template / weight scan was performed.

## 1. What was pre-registered

`docs/M1_ZSPA_PREREG_20261105.md` (sha256 `8160bebbf35f277c5289b27153b8892d3c0602a2fdf91f32c568c4132d3d84f8`),
written before any Gate-0 correlation or optimizer step.

- Source: 24 fixed affect adjectives x 3 fixed cloze templates, scored by the frozen
  local `pretrained/roberta-base` MLM on the 6657 unlabeled train sentences, the
  400 seed0/fold0 training sentences and the 100 fold-out sentences (label-free).
- Side vector (21-d): 12 PCA components of the 72-d profile (PCA + whitening fit on
  the 6657 corpus only) + 9 template/dimension pole aggregates z-scored on the corpus.
- Model: `pred = head(pooled) + Linear(21,3,bias=False)(side)`, side weights
  zero-initialized; encoder+head lr 5e-6, side lr 1e-3 (pre-registered, not tuned),
  96 steps, batch 16, same data order/dropout seed in all arms.
- `ctrl`: same model and 96 steps with a zero side vector (side branch stays exactly
  zero) - matched pure-supervision control. `shuf`: side rows permuted within the
  400 train rows and within the 100 holdout rows - negative control.

## 2. Gate 0: information gate PASS (frozen label-free encoder)

Ridge 5-fold OOF on the 400 training labels, macro over V/A/D, 1-5 scale. Features
come from `pretrained/roberta-base-simcse` (trained on unlabeled text only), so the
gate cannot inherit the 1600 supervised steps of `base.pth`.

| arm | MAE | Pearson | CCC | R^2 |
|---|---:|---:|---:|---:|
| base (768-d) | 0.191841 | 0.3547 | 0.2748 | 0.1256 |
| **base + ZSPA** | **0.187688** | **0.4008** | **0.3195** | **0.1667** |
| base + shuf | 0.192708 | 0.3469 | 0.2694 | 0.1186 |

- `zspa - base`: dMAE **-0.004153**, dCCC **+0.044715**, dR2 +0.041062.
- `zspa - shuf`: dMAE **-0.005020**, dCCC **+0.050180**.
- Per-dim CCC gain vs base: V +0.0694, A +0.0152, D +0.0495; per-dim MAE gain:
  V -0.00789, A -0.00155, D -0.00302.
- G1, G2, G3 all passed (PCA-12 explained variance 0.7975; max side-column
  correlation 0.786).

So the profile is not redundant with the label-free sentence representation: it
adds real V/A/D information, including a non-trivial A/D component.

## 3. Attempt 1 (preserved, invalid): side vector not standardized

The first side-feature build did **not** whiten the 12 PCA components, so the 21
columns were not standardized (holdout std of the first column 6.19 instead of ~1),
contrary to the pre-registration. Two arms were run before this was found:

| arm | MAE | CCC | R^2 |
|---|---:|---:|---:|
| ctrl | 0.150793 | 0.482822 | 0.341357 |
| zspa (unwhitened) | 0.158643 | 0.469953 | 0.316463 |

`zspa - ctrl`: dMAE +0.007850, dCCC -0.012869. The attempt is logged as
`R20261105-RESEARCH0010-ZSPA-PILOT-ATTEMPT1` with status
`invalidated_implementation_deviation`; it does not test the pre-registered
standardized candidate. The pre-registration, thresholds and side lr were not
changed. One compliance rerun with the standardized vector follows.

## 4. Gate 1 (pre-registered, standardized): NO-GO

Seed0/fold0, 100 fold-out rows, Student Raw, 1-5 scale. Base:
`outputs/simcse_e0/seed0_fold0/base.pth` (sha256 `43db126e...`), same 96 steps.

| arm | MAE | Pearson | CCC | R^2 |
|---|---:|---:|---:|---:|
| ctrl | **0.150793** | 0.5876 | **0.482822** | **0.341357** |
| zspa | 0.153386 | 0.5725 | 0.472888 | 0.322096 |
| shuf | 0.152146 | 0.5916 | 0.491396 | 0.342305 |

| contrast | dMAE | dCCC | dR2 |
|---|---:|---:|---:|
| zspa - ctrl | **+0.002593** | **-0.009934** | **-0.019261** |
| zspa - shuf | +0.001239 | -0.018508 | -0.020209 |
| shuf - ctrl | +0.001353 | +0.008574 | +0.000948 |

- Per-dim zspa MAE deltas vs ctrl: V +0.00395, A +0.00162, D +0.00221 (all worse).
- Per-dim zspa CCC deltas vs ctrl: V -0.01295, A -0.01612, D -0.00074.
- Training L1 at step 96: ctrl 0.009496, zspa 0.013110, shuf 0.012959. The side
  branch makes the *training* fit worse, not just the held-out fit.
- Paired bootstrap (B=10000): dMAE mean +0.002591, CI95 [-0.000499, +0.005699];
  dCCC mean -0.010522, CI95 [-0.028839, +0.005038]; dR2 mean -0.020639,
  CI95 [-0.045596, -0.000564]. The only CI excluding 0 is the R^2 loss.

Student Final (existing VRR post-processing), reported only:

| arm | MAE | Pearson | CCC | R^2 |
|---|---:|---:|---:|---:|
| ctrl | 0.151721 | 0.5886 | 0.516047 | 0.350298 |
| zspa | 0.152921 | 0.5836 | 0.511724 | 0.342227 |
| shuf | 0.152259 | 0.5949 | 0.523329 | 0.354566 |

Final does not rescue the Raw failure.

### Gate-1 checks

| check | requirement | result |
|---|---|---|
| MAE gain | <= -0.0020 | **fail** (+0.00259) |
| CCC gain | >= +0.0050 | **fail** (-0.00993) |
| specificity vs shuf | dMAE <= -0.0010 or dCCC >= +0.0030 | **fail** |
| per-dim R^2 | none < -0.10 | pass (V 0.549, A 0.201, D 0.216) |
| SD ratio | not lower by >0.03 | pass (V -0.003, A +0.010, D +0.015) |

## 5. Interpretation

1. **The source is informative but the injection mechanism is wrong.** Gate 0 shows
   that a ridge can extract about -0.004 MAE and +0.045 CCC from the 21 side
   dimensions on top of the label-free SimCSE feature. In the actual 96-step
   fine-tune, the same side vector *degrades* the readout by +0.0026 MAE and
   -0.0099 CCC, and is worse than the row-permuted control.
2. **A random side branch is a better regularizer than the real one.** `shuf`
   (same 63 parameters, same compute, no sentence-profile pairing) improves CCC by
   +0.0086 vs ctrl while zspa loses -0.0099. The structured side signal therefore
   actively misleads the joint optimization, while an unstructured perturbation
   behaves like mild noise regularization.
3. **Training loss rises with the real branch** (0.01311 vs 0.00950), so this is
   not classical overfitting of the side weights; the side branch changes the
   direction of the main-model updates under the shared L1 loss and 96-step budget.
4. **Gate-0 transfer gap.** A signal gate run on a label-free encoder can
   substantially overestimate what the supervised fine-tuned base can absorb. This
   candidate is a clean example: the information is real, the end-to-end model
   still loses.
5. This closes the "zero-shot profile as input features" form. It does not show
   that the profile is useless, only that this residual-branch training signal at
   the 96-step / side-lr 1e-3 budget is harmful. Any different injection (e.g. a
   frozen closed-form residual, or a different adapter) would be a new candidate
   with its own pre-registration, not a repair of this one.

## 6. Discipline

- No DEV and no TEST read. Holdout labels used only to write the OOF row and
  metrics after training. Holdout text was used only for label-free MLM scoring
  and encoding, as any encoder would at inference; it is not in the unlabeled
  corpus.
- No historical checkpoint/prediction overwritten. New worktree
  `Semi-Supervised-Regression-zspa`, branch `m1/zspa`, from `8cd2a34`.
- The Supervisor held `/root/autodl-tmp/rankup_project/supervisor_gpu.lock`; the
  Worker did not acquire or wrap GPU commands in flock.
- All runs appended to
  `Semi-Supervised-Regression-comp2/outputs/auto_search/run_history.jsonl`
  (Gate 0, invalidated attempt 1, final pilot). Append only.

## 7. Assets

- Pre-registration: `docs/M1_ZSPA_PREREG_20261105.md`
- Gate 0: `outputs/zspa/zspa_gate0.json`, `outputs/zspa/logs/zspa_gate0.log`
- Side features: `outputs/zspa_fix1/side_features.parquet`,
  `outputs/zspa_fix1/zspa_meta.json` (standardized); the unwhitened attempt is
  preserved in `outputs/zspa/side_features.parquet`
- Pilot: `outputs/zspa/seed0_fold0_fix1/{ctrl,zspa,shuf}/`
  (`oof_predictions.parquet`, `zspa_metrics.json`, `run_config.json`,
  `label_isolation.json`), logs in `outputs/zspa/logs/*_fix1.log`
- Summary: `outputs/zspa/zspa_summary.json`
- Code: `scripts/vad_research/zspa_score.py`, `zspa_gate0.py`,
  `train_zspa_fold.py`, `zspa_summarize.py`, `append_history_zspa.py`
