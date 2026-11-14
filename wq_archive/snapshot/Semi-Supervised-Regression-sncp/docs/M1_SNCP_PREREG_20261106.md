# M1 SNCP (Semantic-Neighbor Contrastive Pretraining) — pre-registration

**Frozen before any SNCP pretraining or supervised pilot: 2026-11-06 04:15 (+08:00).**
This document is written before the formal Gate-0 script is run. Thresholds, arms,
pair construction and stop rules below must not be changed after seeing Gate-0 or
pilot results. Any revision requires a separate file marked "post-hoc revision" and
must report both the old and the new conclusion.

## 0. Position in the project

- Strongest pure-supervision reference: E0* = MLP 1600 steps (OOF Macro-MAE 0.17641).
- Component-1 GO: UVR-SimCSE (6,657 unlabeled texts, dropout-positive InfoNCE), then the
  matched 1600-step L1 base + 96-step pure-supervision readout; 3-seed OOF Macro-MAE
  0.17105, Pearson 0.5165, CCC 0.4119, R² 0.2806.
- Canonical seed0/fold0 SimCSE control: Macro-MAE ≈ 0.15104 raw, CCC ≈ 0.4984 raw.
- The project's mechanism reading after UFA/JSR/FSCV is that the usable semi-supervised
  lever is a **better label-free initialisation**, not a regulariser added to the
  1600-step supervised fit. FSCV changed the *view of the same sentence* (function-word
  masking) and failed; its view stayed too close to the dropout view.
- SNCP changes the **positive source**: instead of two dropout views of one sentence,
  the positive is a *different sentence* chosen by semantic nearest-neighbour retrieval
  from the unlabeled corpus. This is a new unlabeled information source (the corpus's
  semantic neighbour graph) and a new pretraining signal (cross-sentence InfoNCE).

## 1. Hypothesis

Dropout-positive SimCSE teaches invariance to token dropout within one sentence. It
does not teach invariance to **lexical/semantic paraphrase across sentences**. A
contrastive encoder trained with a semantic nearest-neighbor as the positive should map
different wordings of the same meaning to nearby representations, producing a
label-free initialisation that transfers better to the 400-label VAD fit than the
dropout-positive SimCSE initialisation.

This is a pretraining candidate, not a supervised-time regulariser: the 1600+96
supervised recipe, the regression head and the inference post-processing are unchanged.

## 2. Information source and training signal

| Item | SNCP |
|---|---|
| Information source | 6,657 unlabeled EmoBank train sentences (intersection of lb500_s0/s1/s2 `train_ulb`; ids sha256 `b079749f7751ae718e626e0e0414ca5707ec3a7e48605074a8f79fb45ea98f05`). Frozen SimCSE mean-pooled L2-normalized features are used **only to choose neighbour pairs**. No VAD labels, no pseudo-labels, no teacher, no external lexicon, no DEV/TEST. |
| Pair construction | Directed **top-1 cosine neighbour** for every corpus sentence, excluding self, exact duplicate normalized text, and pairs with cosine < 0.35. If a positive sentence receives more than 10 incoming edges, keep only its 10 highest-cosine incoming edges (hub cap). The resulting directed pair list is fixed and saved before pretraining. |
| Training signal | InfoNCE between an anchor sentence and its fixed semantic-neighbour sentence; in-batch negatives are the other positives. 1 epoch, lr 3e-5, batch 64, τ=0.2, AdamW wd 0.01, clip 1.0, seed 20261105, starting from `pretrained/roberta-base` (same base and recipe as the canonical SimCSE). |
| Not | ARC / RankUp / ORDRANK (no ranking, no pseudo-rank); not JACF/P0/ACLDP/CPPL/RCMT (no teacher, no pseudo-label, no label transfer, no inference calibration); not DAPT/AMTM/JSR (no MLM or same-sentence InfoNCE rehearsal during fitting); not FSCV (no masking view of the same sentence); not ASC/CxT/DAWS (no adjacent-sentence or document-context positives); not NCCT/LRC/VCC (no graph/contrastive/mixup regulariser during supervised fitting); not UFA (no representation anchor); not ZSPA/FTR/LexRank/LAWS (no external affect lexicon); not APA (no generation/augmentation of labelled text); not variance calibration. |

The only difference between the candidate and the canonical SimCSE control is the
positive source during the 1-epoch pretraining: a retrieved different sentence (SNCP)
vs a dropout view of the same sentence (SimCSE). The random-positive arm is the
negative control: same architecture, same corpus, same pair count, same τ, same
optimizer budget, but each anchor's positive is a random corpus sentence instead of
its semantic neighbour. This isolates "semantic retrieval" from "any cross-sentence
positive / extra pretraining compute".

## 3. Arms

All supervised arms use the identical 400 fold0 train labels, the identical 1600-step
L1 recipe (lr 1e-4, bs 64, wd 0.01, clip 1.0, data-order seed 31000) and the identical
96-step pure-supervision readout (lr 5e-6, bs 16, seed 17000), then the existing VRR
inference post-processing. No unlabeled forward pass and no λ_u in the supervised
stage.

| Arm | Initialisation | Role |
|---|---|---|
| `ctrl` | canonical `pretrained/roberta-base-simcse`; frozen historical seed0/fold0 1600+96 predictions (`outputs/simcse_e0/seed0_fold0/sup96/oof_predictions.parquet`, base sha256 `43db126e…`) | matched pure-supervision control (λ_u=0) |
| `nn` | SNCP encoder: raw RoBERTa + 1 epoch semantic-neighbour InfoNCE | candidate |
| `rnd` | raw RoBERTa + 1 epoch random-positive InfoNCE (same pair count / τ / budget) | negative control |

The canonical `ctrl` base and predictions are reused read-only; they are not
retrained or overwritten. This is the same frozen control used by FSCV, so the new
arms are directly comparable to the component-1 baseline.

## 4. Gate 0 (offline; no pilot unless all pass)

Gate 0 uses **no VAD labels at all**. It uses only the 6,657 unlabeled texts and the
frozen SimCSE encoder.

- **G0.1 Corpus integrity.** Exactly 6,657 sentences; ids sha256 equals
  `b079749f7751ae718e626e0e0414ca5707ec3a7e48605074a8f79fb45ea98f05`; every text is a
  non-empty string; no corpus id overlaps a labelled train id or the fold0 holdout.
- **G0.2 Pair quality.** Directed top-1 pairs after the filters: mean neighbour cosine
  ≥ 0.45; random-pair mean cosine ≤ 0.15; mean neighbour cosine − random mean ≥ 0.25;
  at least 4,000 directed pairs survive; no self-pairs; no exact duplicate-text pairs.
- **G0.3 Hub and diversity control.** At least 2,000 distinct positive sentences;
  maximum in-degree ≤ 10 (by construction); the fraction of anchors whose top-1 cosine
  is < 0.35 is reported and must be ≤ 0.10.
- **G0.4 Objective sanity.** On a fixed 512-pair sample of the frozen SimCSE features
  at τ=0.2: NN-positive InfoNCE loss is in [1.0, 5.0] (trainable, not saturated), NN
  loss ≤ random-positive loss − 1.0, and NN top-1 retrieval accuracy ≥ 0.90. If the
  objective is already at its minimum, the new signal cannot add information.
- **G0.5 Isolation.** No VAD label, holdout label/text, DEV or TEST enters pair
  construction, pretraining or Gate 0. The only labelled text used anywhere in SNCP is
  the 400-sentence fold0 supervised training set at the fine-tuning stage.

Any G0 failure → `NO-GO`, no optimizer step for the pretrained encoders or supervised
arms, no pilot, no tuning. A pass allows exactly one pilot.

## 5. Gate 1 (bounded seed0/fold0 pilot; Student Raw primary)

Paired bootstrap over the 100 fold0 holdout samples, B=10000, fixed seed 20261106.
The primary contrast is `nn − ctrl` (does the new positive source beat the canonical
dropout-positive SimCSE under the identical supervised recipe?).

- **P1** `ΔMAE(nn − ctrl) ≤ −0.0020` and its 95% CI upper bound < 0.
- **P2** `ΔCCC(nn − ctrl) ≥ +0.0050` and its 95% CI lower bound > 0.
- **P3 (specificity)** `ΔMAE(nn − rnd) ≤ −0.0010` or `ΔCCC(nn − rnd) ≥ +0.0030`.
- **P4** no per-dimension OOF R² < −0.10 for `nn`.
- **P5** no per-dimension SD-ratio drop > 0.03 vs `ctrl` for `nn`.

All five must pass for `GO_CANDIDATE`. Student Final (VRR) is reported but cannot
rescue a failed Student Raw. Any failure → `NO-GO`; no seeds 1/2, no five-fold, no
temperature/lr/epoch/pair-k/pair-threshold scan, no post-hoc threshold change.

## 6. Stop and budget rules

- Gate 0 fail or Gate 1 fail: stop immediately, write the result and append the remote
  `run_history.jsonl`; do not run the remaining arm(s) for a failed candidate.
- NaN, OOM, non-finite predictions, or any per-dim R² < −0.10: stop and record.
- GPU lock: Supervisor holds `/root/autodl-tmp/rankup_project/supervisor_gpu.lock`.
  The Worker does not re-acquire it and runs protected GPU commands directly.
- No 478 MB checkpoint is written. The pretrained encoder is kept in memory and
  immediately fine-tuned in the same process; predictions, statistics, state hashes
  and logs are kept.
- Budget: two 1-epoch pretrainings (≈2–4 min each) and two 1600+96 supervised pilots
  (≈3 min each) on one RTX 4090. `ctrl` is the frozen historical control and costs no
  GPU. Historical models/baselines are never touched.

## 7. Pre-freeze feasibility disclosure

Before freezing this document, a **label-free** feasibility probe measured (a) top-1
neighbour cosine on the frozen SimCSE features (mean 0.586, random 0.080), and (b) the
frozen-feature InfoNCE loss at several temperatures (τ=0.2: NN 3.45 vs random 6.33,
NN top-1 accuracy 1.00). No VAD label, holdout label/text, DEV or TEST was read. The
probe was used only to fix the pretraining temperature (τ=0.2) and the neighbour
construction; it is not a result and does not change any Gate-1 threshold.

## 8. Artifacts

- Worktree: `/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-sncp`
- Branch: `m1/sncp` (from `8cd2a34`)
- Prereg: this file
- Pairs: `outputs/sncp/pairs/pairs.npz`, `pairs_stats.json`, `run_config.json`
- Gate 0: `outputs/sncp/gate0/gate0.json`, `gate0_features.npz`
- Pilot: `outputs/sncp/seed0_fold0/{nn,rnd}/oof_predictions.parquet`,
  `.../train_stats.json`, `.../label_isolation.json`, `.../run_config.json`
- Summary: `outputs/sncp/seed0_fold0/sncp_summary.json`
- Result doc: `docs/M1_SNCP_RESULT_20261106.md`
- History: `/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-comp2/outputs/auto_search/run_history.jsonl` (append-only)
