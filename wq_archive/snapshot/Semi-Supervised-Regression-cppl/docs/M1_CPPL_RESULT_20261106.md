# RESEARCH_0012 CPPL Gate 0: NO-GO (2026-11-06)

## 0. Decision

**CPPL (Cross-Perspective Pseudo-Labeling) = NO-GO at the pre-registered Gate 0.
No matched-control pilot was trained, no seeds 1/2 and no five-fold were run.**

The candidate used EmoBank's **writer-perspective V/A/D** on the same 400 fit
sentences as an auxiliary target, plus a frozen writer teacher distilled on the
7562 unlabeled texts. The writer signal is real and learnable (ridge Macro-CCC
0.193; V 0.375 / A 0.142 / D 0.061), the teacher does not collapse
(prediction std 0.042 / 0.028 / 0.020), and the unlabeled term is not a no-op
(gradient ratio 1.081). But the frozen independence gate G0.2 failed: the
published reader VAD is already too close to the writer VAD for the writer view
to count as a meaningfully independent signal under the pre-registered
effect-size bar (main-vs-writer mean absolute difference on the 1-5 scale:
V **0.123**, A **0.156**, D **0.121**; only 1/3 dims reaches 0.15, the rule
requires 2/3).

Per the pre-registration, any G0 failure ends the candidate. The threshold was
**not** revised after seeing this result.

## 1. Candidate and pre-registration

- Pre-registration:
  `/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-cppl/docs/M1_CPPL_PREREG_20261106.md`,
  sha256 `ec705ed2c4c97f43963d7a18ca82608a6f2169bf768465e8acbdc99d193a7b26`,
  written before Gate 0 ran.
- New information: EmoBank `writer.csv` V/A/D for the 400 fit sentences, a second
  human annotation perspective never used in any earlier training run.
- Main target and evaluation remain the official reader `V_norm/A_norm/D_norm`.
- Unlabeled corpus used as text only; its hidden reader/writer labels are never
  read.
- Arms pre-registered: `ctrl` (reader-only 96-step matched control), `mtl`
  (reader + 0.5 writer-label L1), `cppl` (mtl + 0.5 frozen-writer-teacher
  distillation on unlabeled text), `shuf` (same with teacher targets permuted).
  None of the training arms was run because Gate 0 stopped first.

## 2. Gate 0 results (400 fit rows and 7562 unlabeled texts; no holdout labels)

| gate | requirement | measured | pass |
|---|---|---|---|
| G0.1 writer signal | ridge Macro-CCC ≥ 0.15 and ≥2/3 dims CCC ≥ 0.10 | macro **0.1925**; V 0.375 / A 0.142 / D 0.061 | **yes** |
| G0.2 independence | main-vs-writer MAD ≥ 0.15 on ≥2/3 dims and corr < 0.90 on ≥2/3 dims | MAD V 0.123 / A 0.156 / D 0.121 (1/3); corr V 0.876 / A 0.799 / D 0.733 (3/3) | **no** |
| G0.3 teacher non-collapse | per-dim std ≥ 0.02 on ≥2/3 dims, finite | 0.0417 / 0.0282 / 0.0204; finite | **yes** |
| G0.4 gradient ratio | aux grad / labeled reader grad ∈ [0.01, 10] | **1.081** (reader 1.2656, aux 1.3676) | **yes** |

Teacher: 96-step L1 readout on the 400 writer labels from the fixed `base.pth`;
last training L1 **0.037843**. Its 7562 unlabeled writer predictions are saved
for a future candidate but were not used by any student.

## 3. Why G0.2 failed: the published target already contains most of the writer view

The exploratory writer-vs-**reader.csv** MAD (0.246 / 0.313 / 0.240) is not the
right independence test: the published `V_norm/A_norm/D_norm` is closer to the
writer view than to `reader.csv` on these sentences. Against the actual training
target, the writer view is much closer (MAD 0.123 / 0.156 / 0.121; correlation
0.876 / 0.799 / 0.733). Only the A dimension clears the pre-registered 0.15
effect-size bar. The pre-registered gate used the correct comparison; it was
frozen before this number was computed, and it is the reason the candidate stops.

This is a useful negative result for the project: the writer perspective is
**predictable** (G0.1) but **not independent enough** of the published reader
target to be the "truly independent information source" that the diagnosis
report asked for. It is mostly a second noisy view of the same construct, not a
new signal.

## 4. What the passing gates would have implied (not a GO)

G0.1/G0.3/G0.4 show that, had G0.2 passed, the planned pilot was technically
well-posed: the writer target is learnable, the teacher does not collapse, and
the unlabeled distillation term would have carried about the same gradient
magnitude as the labeled reader L1 at the fixed weight 0.5 (ratio 1.08 at
weight 1.0). That is a statement about experimental design only, not about
expected performance.

## 5. Stop rule executed

- No `ctrl`/`mtl`/`cppl`/`shuf` 96-step training.
- No matched pure-supervision control training and no pilot metrics.
- No seeds 1/2, no five-fold, no scan of writer weight, unlabeled weight,
  teacher steps, teacher target, architecture or loss.
- No historical model, baseline, prediction or checkpoint overwritten.
- No checkpoint saved (disk ~3.5 GB free).

## 6. Discipline

- Only the 400 fit writer rows were retained; writer rows for the 100 holdout
  sentences or any unlabeled sentence were discarded at load time.
- No holdout reader label entered any Gate 0 computation. The shared loader
  materialised the 500-row label table, but the 100 holdout rows were not used;
  no holdout writer label was read at all.
- DEV and official TEST were not read.
- Supervisor held
  `/root/autodl-tmp/rankup_project/supervisor_gpu.lock`; the Worker did not
  acquire or wrap GPU commands in flock and ran Gate 0 directly.
- Gate 0 appended to
  `/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-comp2/outputs/auto_search/run_history.jsonl`
  as `R20261106-RESEARCH0012-CPPL-GATE0` (status `no_go`, exit code 0, 40 GPU
  seconds).

## 7. Assets (absolute paths)

- Pre-registration:
  `/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-cppl/docs/M1_CPPL_PREREG_20261106.md`
  (sha256 `ec705ed2…`)
- Gate 0 result:
  `/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-cppl/outputs/cppl/gate0/gate0.json`
  (sha256 `552be16b…`)
- Frozen teacher predictions:
  `/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-cppl/outputs/cppl/gate0/teacher_unlabeled_preds.npy`
  (sha256 `2fe1f52d…`)
- Gate 0 log:
  `/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-cppl/outputs/cppl/logs/cppl_gate0.log`
- Code:
  `/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-cppl/scripts/vad_research/cppl_gate0.py`
  (sha256 `4a968e27…`), `.../append_history_cppl.py`
- Shared ledger:
  `/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-comp2/outputs/auto_search/run_history.jsonl`
  (22 lines after append, sha256 `fa4b98f0…`)

## 8. Next step (not executed here)

Do not retry CPPL with a relaxed G0.2, and do not reuse the writer view as if it
were independent. If the writer/reader gap is to be exploited, it should be a
new candidate with its own pre-registration, e.g. modelling the **writer-reader
disagreement** (or the annotator dispersion) as an explicit auxiliary target,
rather than treating the writer mean as an independent label source. Any such
candidate must first show that the gap itself is predictable and not already
encoded by the reader target.
