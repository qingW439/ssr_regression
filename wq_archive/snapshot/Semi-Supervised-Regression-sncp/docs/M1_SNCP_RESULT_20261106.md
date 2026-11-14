# M1 SNCP (Semantic-Neighbor Contrastive Pretraining) — seed0/fold0 result: NO-GO

**Run: RESEARCH_0020, 2026-11-06. Prereg: `docs/M1_SNCP_PREREG_20261106.md`
(sha256 `cb17cbe2e75a09b336bd0f3b10e6e21f9849d8e749aa8f65992e56ac39efdce5`,
commit `28b0aec`, frozen before the formal Gate 0).**
**Worktree: `/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-sncp`,
branch `m1/sncp`, from `8cd2a34`. No historical model, baseline, prediction or
checkpoint was overwritten. No DEV/TEST read.**

## 0. Decision

**SNCP = NO-GO at the frozen seed0/fold0 Gate 1.** The semantic-neighbour
pretraining changed the encoder and learned its objective (pretraining InfoNCE
4.037 → 1.038), but the resulting initialization was **worse** than the canonical
dropout-positive SimCSE control on the supervised VAD fit:

- Student Raw Macro-MAE **0.154298** vs control **0.151035** (Δ = **+0.003262**,
  95% CI [−0.004183, +0.010727]); the pre-registered P1 required ≤ −0.0020 with CI
  upper < 0.
- Macro-CCC **0.498851** vs **0.498411** (Δ = **+0.000440**, 95% CI
  [−0.040963, +0.040229]); the pre-registered P2 required ≥ +0.0050 with CI lower > 0.
- Macro-R² **0.338198** vs **0.346917** (Δ = −0.008719).

P1 and P2 fail, and the MAE point estimate is in the **wrong direction**, so this is
not an n=100 power failure. Per the frozen rule the negative-control `rnd` arm was
not trained and P3 is recorded as `not_run`; no seeds 1/2, no five-fold, no
temperature/lr/epoch/pair-k/threshold scan, and no post-hoc threshold change.

## 1. Gate 0 (label-free, PASS after a metric correction)

Gate 0 used no VAD labels. It encoded the 6,657 unlabeled sentences with the frozen
SimCSE encoder, built directed top-1 neighbour pairs (cosine ≥ 0.35, exact-duplicate
text removed, in-degree capped at 10), and checked the frozen-feature InfoNCE task.

| Check | Requirement | Measured | Pass |
|---|---|---|---|
| G0.1 corpus integrity | 6,657; ids sha256 `b079749f…` | 6,657; hash match | ✓ |
| G0.2 pair quality | mean cos ≥ 0.45; random ≤ 0.15; gap ≥ 0.25; ≥ 4,000 pairs | **0.5798**; **0.0839**; gap **0.4959**; **6,626** pairs | ✓ |
| G0.3 hub/diversity | ≥ 2,000 unique positives; max in-degree ≤ 10; low-cos ≤ 0.10 | **3,808**; **10**; **0.0** | ✓ |
| G0.4 objective sanity | NN loss ∈ [1, 5]; NN ≤ random − 1.0; top-1 retrieval ≥ 0.90 | **3.911**; random **6.336** (gap **2.425**); **0.9395** | ✓ |
| G0.5 isolation | no labels / holdout / DEV / TEST | none read | ✓ |

Pair statistics: q05/q50/q95 cosine **0.412 / 0.560 / 0.822**; 40 low-cosine
candidates and 249 duplicate-text candidates were dropped; **0** duplicate pairs
survived; max cosine 0.9919.

### 1.1 Metric correction (disclosed, no threshold change)

The **first** Gate-0 invocation used the InfoNCE **argmax classification accuracy**
for G0.4 and reported 0.8887, just below the frozen 0.90 threshold. That metric is
depressed when several anchors share the same positive: an anchor whose positive is
scored highest but at another anchor's index is counted wrong even though its
retrieval is correct. The pre-registered quantity is **top-1 retrieval accuracy**, so
the metric was changed to the rank of the true positive among the 512 sampled
positives. The corrected value is **0.9395** (top-5 1.0000, MRR 0.9691); the
argmax value is retained as a diagnostic. No threshold, sample, pair list, seed or
candidate was changed. The invalid first output is preserved as
`outputs/sncp/gate0/gate0_attempt1_argmax_INVALID.json` (sha256 `631522c1…`) and
recorded in `run_history` as `...-GATE0-ATTEMPT1-INVALID`; no decision used it.

## 2. Pilot (seed0/fold0, n=100 holdout; Student Raw primary)

The `nn` arm started from raw `roberta-base`, ran 1 epoch (104 steps) of
semantic-neighbour InfoNCE (τ=0.2, lr 3e-5, bs 64), then the unchanged 1600-step L1
base + 96-step pure-supervision readout. The `ctrl` is the frozen canonical
SimCSE seed0/fold0 1600+96 control (`base.pth` sha256 `43db126e…`; predictions
sha256 `63cadd76…`), reused read-only.

| Arm | Raw MAE | Raw Pearson | Raw CCC | Raw R² | Raw SD ratio |
|---|---:|---:|---:|---:|---:|
| `ctrl` (SimCSE, frozen) | **0.151035** | **0.592999** | 0.498411 | **0.346917** | **0.550725** |
| `nn` (SNCP) | 0.154298 | 0.583592 | **0.498851** | 0.338198 | 0.566521 |
| `rnd` (negative control) | not trained | — | — | — | — |

Student Final (VRR, reported only; cannot rescue Raw):

| Arm | Final MAE | Final Pearson | Final CCC | Final R² | Final SD ratio |
|---|---:|---:|---:|---:|---:|
| `ctrl` | **0.151142** | **0.601887** | **0.531544** | **0.359874** | 0.609854 |
| `nn` | 0.155107 | 0.589679 | 0.526020 | 0.346599 | 0.621517 |

Paired bootstrap (B=10000, 100 holdout samples, seed 20261106), Student Raw:

| Contrast | ΔMAE [95% CI] | ΔCCC [95% CI] | ΔR² |
|---|---:|---:|---:|
| `nn − ctrl` | **+0.003262** [−0.004183, +0.010727] | **+0.000440** [−0.040963, +0.040229] | −0.008719 |

Per-dimension Student Raw:

| Arm | V MAE / CCC / R² / SD | A MAE / CCC / R² / SD | D MAE / CCC / R² / SD |
|---|---|---|---|
| `ctrl` | **0.1848 / 0.6861 / 0.5674 / 0.6085** | 0.1328 / 0.4354 / 0.2360 / 0.5940 | **0.1355 / 0.3737 / 0.2373 / 0.4497** |
| `nn` | 0.1905 / 0.6525 / 0.5092 / 0.6405 | **0.1327 / 0.4721 / 0.2948 / 0.5759** | 0.1397 / 0.3719 / 0.2106 / 0.4832 |

## 3. Frozen Gate-1 checks

| Check | Requirement | Measured | Pass |
|---|---|---|---|
| P1 | `nn−ctrl` ΔMAE ≤ −0.0020 and CI upper < 0 | +0.003262; CI upper +0.010727 | ✗ |
| P2 | `nn−ctrl` ΔCCC ≥ +0.0050 and CI lower > 0 | +0.000440; CI lower −0.040963 | ✗ |
| P3 | `nn−rnd` ΔMAE ≤ −0.0010 or ΔCCC ≥ +0.0030 | negative control not trained (P1/P2 already failed) | not_run |
| P4 | no per-dim Raw R² < −0.10 | min 0.2106 (D) | ✓ |
| P5 | no per-dim SD-ratio drop > 0.03 vs ctrl | `ctrl − nn` SD difference: V −0.0320, A +0.0181, D −0.0335; all ≤ 0.03 (negative = `nn` has higher SD) | ✓ |

`gate1_pass = false`.

## 4. Mechanism reading

1. **The pretraining objective was learned, but it did not transfer.** The
   semantic-neighbour InfoNCE fell from 4.037 to 1.038 in 104 steps, so the encoder
   did learn to pull neighbours together; this was not a no-op like the saturated
   function-word view.
2. **The learned invariance is not affect-preserving.** V (the most reliable VAD
   dimension) degraded: MAE 0.1848 → 0.1905, CCC 0.6861 → 0.6525, R² 0.5674 → 0.5092.
   D also degraded. Only A improved (CCC 0.4354 → 0.4721, R² 0.2360 → 0.2948), a
   dimension trade-off that does not move the macro target. Cross-sentence semantic
   neighbours are often topically related but affect-different; pulling them together
   removes V/D information that the supervised fit needs.
3. **This is consistent with the project-wide pattern.** FSCV (same-sentence masking),
   ASC (adjacent-sentence positives), NCCT (graph contrastive during fitting) and now
   SNCP (semantic-neighbour positives during pretraining) all fail to improve the VAD
   fit. The usable semi-supervised lever is not "another invariance"; the earlier
   probes already showed that the frozen SimCSE space is highly isotropic and that
   generated paraphrases with verified affect preservation (APA) are the only
   augmentation with a positive point estimate.
4. **The negative control is not the missing evidence.** The candidate arm is worse
   than the control in the wrong direction on MAE, so a random-positive arm could only
   show that SNCP is *less harmful* than random positives; it cannot make SNCP a GO.

## 5. Relation to prior routes (why this was not a repeat)

SNCP changes the **positive source of the 1-epoch contrastive pretraining** from a
dropout view of the same sentence (SimCSE) to a **different sentence selected by
semantic nearest-neighbour retrieval** from the unlabeled corpus. It is not ARC /
RankUp / ORDRANK (no ranking), not JACF/P0/ACLDP/CPPL/RCMT (no teacher, pseudo-label,
label transfer or inference calibration), not DAPT/AMTM/JSR (no MLM or same-sentence
rehearsal during fitting), not FSCV (no masking view of the same sentence), not
ASC/CxT/DAWS (no adjacent-sentence or document context), not NCCT/LRC/VCC (no
graph/contrastive/mixup regulariser during supervised fitting), not UFA (no
representation anchor), not any external lexicon, and not APA (no generation of
labelled text). The result adds a clean negative: **semantic-neighbour contrastive
pretraining is not a better VAD initialization than dropout-positive SimCSE.**

## 6. Assets and records

- Prereg: `docs/M1_SNCP_PREREG_20261106.md` (sha256 `cb17cbe2…`, commit `28b0aec`)
- Gate 0 (corrected): `outputs/sncp/gate0/gate0.json` (sha256 `beb4b51e…`)
- Invalid first Gate 0: `outputs/sncp/gate0/gate0_attempt1_argmax_INVALID.json`
  (sha256 `631522c1…`)
- Pairs: `outputs/sncp/pairs/pairs.npz` (sha256 `7ea91f43…`), `pairs_stats.json`,
  `run_config.json`
- Pilot predictions: `outputs/sncp/seed0_fold0/nn/oof_predictions.parquet`
  (sha256 `8bf38760…`)
- Pilot stats: `outputs/sncp/seed0_fold0/nn/train_stats.json` (sha256 `6235ddcd…`),
  `run_config.json` (config hash `sha256:44d578fb…`), `label_isolation.json`
- Summary: `outputs/sncp/seed0_fold0/sncp_summary.json` (sha256 `ecb53a3c…`)
- Logs: `outputs/sncp/logs/gate0.log`, `gate0_corrected.log`, `train_nn.log`,
  `summarize.log`
- Code: `scripts/vad_research/{sncp_common,sncp_gate0,train_sncp_arm,sncp_summarize,sncp_history}.py`
- History (append-only): `.../comp2/outputs/auto_search/run_history.jsonl`
  - `R20261106-RESEARCH0020-SNCP-GATE0-ATTEMPT1-INVALID` (line 45, invalidated)
  - `R20261106-RESEARCH0020-SNCP-GATE0` (line 46, diagnostic_pass)
  - `R20261106-RESEARCH0020-SNCP-NN` (line 47, ok)
  - `R20261106-RESEARCH0020-SNCP-FINALIZE` (line 48, no_go)
- GPU lock: Supervisor held `/root/autodl-tmp/rankup_project/supervisor_gpu.lock`;
  the Worker did not re-acquire it and ran the protected commands directly.
- No checkpoint was written; the pretrained encoder was kept in memory and
  immediately fine-tuned. No historical model, baseline or prediction was touched.
- No DEV/TEST read; no holdout label/text used in pretraining, pair construction or
  model selection.

## 7. Status

`SNCP = NO-GO` at the seed0/fold0 pilot; `M1 = NOT_COMPLETED`. Do not rerun SNCP with
a different temperature, pair-k, cosine threshold or pretraining length on this frozen
record. A future contrastive-pretraining candidate must first show that its positive
pairs preserve VAD (e.g., on held-in labels) rather than only topical/semantic
similarity, and must use a Gate-0 retrieval metric that is not confounded by shared
positives.
