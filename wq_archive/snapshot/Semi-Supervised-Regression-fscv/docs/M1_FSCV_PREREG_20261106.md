# M1 FSCV (Frequency-Structured Contrastive Views) — pre-registration

**Frozen before any FSCV training or metric computation: 2026-11-06 03:00 (+08:00).**
This document is written before the Gate-0 script is run. Thresholds, arms, and stop
rules below must not be changed after seeing results. Any revision requires a separate
file marked "post-hoc revision" and must report both old and new conclusions.

## 0. Position in the project

- Strongest pure-supervision reference: E0* = MLP 1600 steps (OOF Macro-MAE 0.17641).
- Component-1 GO: UVR-SimCSE (6657 unlabeled texts, dropout-positive InfoNCE), then the
  matched 1600-step L1 base + 96-step pure-supervision readout; 3-seed OOF Macro-MAE
  0.17105, Pearson 0.5165, CCC 0.4119, R² 0.2806.
- On seed0/fold0 the canonical SimCSE control is Macro-MAE ≈ 0.1502 (raw) / 0.1521
  (VRR), CCC ≈ 0.4834 raw.
- UFA (representation anchoring) and JSR (continued SimCSE during supervised fitting)
  were NO-GO. UFA's mechanism reading: under 400 labels / 125M encoder, constraining
  the supervised representation weakens the adaptation that VAD generalisation needs;
  the usable direction is a **better label-free initialisation**, not a regulariser.

FSCV tests exactly that direction with a new label-free view. It does not sweep ARC
weight, learning rate, layer decay, or any supervised hyperparameter.

## 1. Hypothesis

The standard SimCSE view is two dropout samples of the same sentence. Dropout removes
tokens indiscriminately, including affect-bearing content words. If one view instead
masks only **closed-class / function words** (articles, pronouns, prepositions,
conjunctions, auxiliaries, modals, common particles), the positive pair is a
semantically mild corruption that removes syntactic glue while preserving the content
words that carry VAD. A contrastive encoder trained on this view should learn a
content-focused, function-word-invariant sentence representation, which is a better
initialisation for the 400-label VAD fit than dropout-only SimCSE.

The view is built from the unlabeled corpus itself: the mask set is the **top-50 most
frequent lower-case word types** of the 6657 unlabeled sentences. No external lexicon,
no NRC-VAD, no pseudo-labels, no teacher, no VAD labels.

## 2. Information source and training signal (difference from rejected routes)

| Item | FSCV |
|---|---|
| Information source | 6657 unlabeled EmoBank train sentences (intersection of lb500_s0/s1/s2 `train_ulb`, ids sha256 `b079749f...`); their own word-frequency table supplies the top-50 function-word mask set. |
| Training signal | InfoNCE between a full-dropout view and a **function-word-masked** view (10% of the sentence's word tokens, drawn only from the top-50 set); 1 epoch, lr 3e-5, bs 64, τ=0.05, AdamW wd 0.01, clip 1.0, seed 20261105. |
| Not | ARC / RankUp / ORDRANK (no ranking, no pseudo-rank); not JACF/P0/ACLDP/CPPL (no teacher, no pseudo-label, no label transfer); not DAPT/AMTM/JSR (no MLM/InfoNCE rehearsal); not APA (no generation/augmentation of labelled text); not ASC/CxT/DAWS (no adjacent-sentence or document context); not UFA (no representation anchor during supervised fitting); not VCC/AMCR/NCC (no VAD-conditioned hard-negative or graph contrastive); not ZSPA/FTR/LexRank/LAWS (no external affect lexicon); not RMSC/VAT/LRC (no output consistency or feature mixup); not variance calibration. |
| Reused only as control | Canonical SimCSE initialisation, and the canonical SimCSE seed0/fold0 1600+96 pure-supervision baseline. |

## 3. Arms

All supervised arms use the identical 400 fold0 train labels, the identical 1600-step
L1 recipe (lr 1e-4, bs 64, wd 0.01, clip 1.0, data-order seed 31000) and the identical
96-step pure-supervision readout (lr 5e-6, bs 16, seed 17000), then the existing VRR
inference post-processing. No unlabeled forward pass and no λ_u in the supervised stage.

| Arm | Init | Pretraining view | Role |
|---|---|---|---|
| `ctrl` | canonical `roberta-base-simcse` | standard dropout SimCSE (already trained) | matched pure-supervision control |
| `fw` | FSCV-function encoder (new) | full view vs top-50-function-word mask, 10% tokens | candidate |
| `cw` | FSCV-content encoder (new) | full view vs non-top-50-content-word mask, same per-sentence mask count | negative control (specificity) |

The canonical `ctrl` base is the frozen component-1 seed0/fold0 model
`outputs/simcse_e0/seed0_fold0/base.pth` (sha256
`43db126e1887f1505c42a9637ca5ed002e9591a8ac9e12b0675ae6f0e53eb3b0`) and its
`sup96/oof_predictions.parquet`. It is not retrained or overwritten. The new `fw`/`cw`
encoders start from the same `pretrained/roberta-base` and use the same pretraining
hyperparameters as SimCSE; only the positive view differs.

## 4. Gate 0 (offline; no pilot unless all pass)

The 100 fold0 holdout texts/labels are **not used** in Gate 0. All probes use only the
400 fold0 training labels with an inner 5-fold split (320 fit / 80 score, 5 repeats).

- **G0.1 Corpus and mask-set integrity.** Exactly 6657 corpus sentences; ids sha256
  equals `b079749f7751ae718e626e0e0414ca5707ec3a7e48605074a8f79fb45ea98f05`;
  the top-50 list is computed only from these sentences; function-word token coverage
  of the corpus is in [0.35, 0.75].
- **G0.2 View fidelity.** On 1000 corpus sentences, using the frozen SimCSE encoder:
  mean cosine(full, fw-masked) ≥ 0.90; mean cosine(full, cw-masked) ≤
  mean cosine(full, fw-masked) − 0.02; mean actual masked token fraction is in
  [0.06, 0.14] for both views.
- **G0.3 Affect preservation.** With the 400 fold0 train labels only, an inner 5-fold
  ridge (α selected inside each fit fold) predicts normalized VAD for full vs masked
  sentences. Mean |ΔVAD| (macro over V/A/D) must satisfy `fw ≤ 0.08` and
  `fw < cw`. This is a manipulation check, not a model-selection metric.
- **G0.4 Probe sanity (no holdout).** Inner 5-fold kNN probe (k=20, cosine, softmax
  τ=0.1) on the 400 train labels: `fw` Macro-MAE ≤ SimCSE Macro-MAE + 0.010 and
  `fw` Macro-CCC ≥ SimCSE Macro-CCC − 0.020. If the new init is already much worse,
  do not spend GPU on the pilot.
- **G0.5 Isolation.** No fold0 holdout, DEV or TEST text/labels in pretraining, mask
  construction, Gate 0, or any choice. No VAD labels for unlabeled text.

Any G0 failure → `NO-GO`, no optimizer step for the supervised base, no pilot, no
tuning. A pass allows exactly one pilot.

## 5. Gate 1 (bounded seed0/fold0 pilot; Student Raw primary)

Paired bootstrap over the 100 holdout samples, B=10000, fixed seed 20261106.

- **P1** `ΔMAE(fw − ctrl) ≤ −0.0020` and its 95% CI upper bound < 0.
- **P2** `ΔCCC(fw − ctrl) ≥ +0.0050` and its 95% CI lower bound > 0.
- **P3 (specificity)** `ΔMAE(fw − cw) ≤ −0.0010` or `ΔCCC(fw − cw) ≥ +0.0030`.
- **P4** no per-dimension OOF R² < −0.10 for `fw`.
- **P5** no per-dimension SD-ratio drop > 0.03 vs `ctrl`.

All five must pass for `GO_CANDIDATE`. Student Final (VRR) is reported but cannot
rescue a failed Student Raw. Any failure → `NO-GO`; no seeds 1/2, no five-fold, no
mask-rate/lr/epoch/temperature scan, no post-hoc threshold change.

## 6. Stop and budget rules

- Gate 0 fail or Gate 1 fail: stop immediately, write the result and append the remote
  `run_history.jsonl`; do not run the remaining arm(s) for a failed candidate.
- NaN, OOM, non-finite predictions, or any per-dim R² < −0.10: stop and record.
- GPU lock: Supervisor holds `/root/autodl-tmp/rankup_project/supervisor_gpu.lock`.
  The Worker does not re-acquire it and runs protected GPU commands directly.
- Budget: two 1-epoch pretrainings (≈5 min each), two 1600+96 supervised pilots
  (≈10 min each) on one RTX 4090. New 478 MB base checkpoints are hashed and deleted
  after readout to respect the 2.0 GB free disk; historical models/baselines are never
  touched. Predictions, summaries, logs, encoder hashes and Gate-0 artifacts are kept.

## 7. Artifacts

- Worktree: `/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-fscv`
- Branch: `m1/fscv` (from `8cd2a34`)
- Prereg: this file
- Gate 0: `outputs/fscv/gate0/gate0.json`, `view_stats.json`, `probe.json`
- Pilot: `outputs/fscv/seed0_fold0/{ctrl,fw,cw}/sup96/oof_predictions.parquet`
- Summary: `outputs/fscv/seed0_fold0/fscv_summary.json`
- Result doc: `docs/M1_FSCV_RESULT_20261106.md`
- History: `/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-comp2/outputs/auto_search/run_history.jsonl` (append-only)
