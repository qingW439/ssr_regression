# M1 candidate pre-registration: CPPL (Cross-Perspective Pseudo-Labeling)

> Written and frozen **before** any CPPL Gate-0 metric, teacher training or pilot
> optimizer step. The sha256 of this file is recorded in every run and in
> `run_history.jsonl`. Thresholds below are not changed after seeing results.
> Task: RESEARCH_0012. Date: 2026-11-06 (Asia/Shanghai).
> Worktree: `/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-cppl`,
> branch `m1/cppl`, from `8cd2a34`.

## 0. One-line hypothesis

A model that must predict **both** the reader-perspective VAD target and the
independent **writer-perspective** VAD of the same sentence learns a less
reader-overfit representation; distilling a frozen writer-perspective teacher on
the 7562 **unlabeled** sentences then regularises the shared encoder further.
The reader head of this CPPL student should beat the matched reader-only 96-step
pure-supervision control by at least 0.0020 Macro-MAE and 0.0050 Macro-CCC on the
seed0/fold0 outer holdout (1-5 scale), with the gain over the writer-label-only
multi-task arm attributable to the unlabeled term.

## 1. Why this is a new candidate (not a repair)

Every previous candidate used either the text alone, the reader labels alone, an
external lexicon, the model's own pseudo-labels, or graph/contrastive geometry.
CPPL uses a **second human annotation perspective that has never entered any
training run in this project**: EmoBank's `writer.csv` V/A/D for the same 500
TRAIN sentences. The writer and reader views are demonstrably not duplicates
(reader-writer per-dimension correlation V 0.64 / A 0.30 / D 0.24; mean absolute
difference 0.25 / 0.31 / 0.24 on the 1-5 scale), while each is predictable from
the text. The unlabeled corpus is used only as **input text**; its hidden
EmoBank labels (reader or writer) are never read.

It is not:

- ZSL / ZSPA / FTR / LexRank: no external lexicon or MLM score is used as an
  absolute VAD target, and no zero-shot side vector is fitted;
- JACF / ACLDP / P0 / PLQ: the unlabeled targets come from a **frozen
  writer-perspective teacher**, not from the student or an EMA of the student;
- RankUp/ARC/ORDRANK: no pairwise rank or ordinal pseudo-label;
- ASC/CxT/NCCT/DAWS/FGRC/LRC/VAT/RMSC/RPCT/VICReg: no graph, contrastive,
  mixup, smoothness or representation-geometry objective;
- distribution alignment / variance calibration: the unlabeled loss is a
  pointwise writer-target distillation; no prediction marginal is matched, and
  no post-hoc rescaling is applied.

## 2. Label budget and isolation

- Sentence budget is unchanged: the same 500 TRAIN sentences of `lb500_s0`, split
  by the fixed `outputs/p0/fold_manifest.json` fold 0 into 400 fit / 100
  fold-out. No additional sentence is labeled.
- The **writer** V/A/D of those 400 fit sentences is a second annotation
  channel already present in the fixed TRAIN split (`writer.csv`). It is an
  auxiliary target only; the evaluated target is always the official
  `V_norm/A_norm/D_norm` (reader) of the 100 fold-out sentences.
- Only writer rows whose id is one of the 400 fit ids are retained. Writer rows
  for the 100 fold-out ids or for any unlabeled id are discarded at load time
  and never enter any computation. The unlabeled corpus is used as text only.
- The 100 fold-out labels (reader) are used only after all predictions are
  frozen, to compute the final metrics. The 100 fold-out **writer** labels are
  never read at all.
- DEV and official TEST are not read.

## 3. Models and arms

Shared base: frozen UVR-SimCSE `base.pth`
(`Semi-Supervised-Regression-comp2/outputs/simcse_e0/seed0_fold0/base.pth`,
sha256 recorded), 96-step readout, L1, AdamW lr 5e-6, wd 0.01, batch 16,
clip 1.0, max_len 128, same seed/order as the ZSPA/FTR matched control.

The student is a two-head model: the base encoder, a **reader head** and a
**writer head**. Both heads are initialised from the base reader head. All arms
use this same two-head model and run exactly the same forward passes, so the
dropout RNG stream and the labeled/unlabeled batch order are identical; only the
loss weights differ.

| arm | writer-label loss | unlabeled writer-distillation loss |
|---|---|---|
| `ctrl` | 0 | 0 (matched pure-supervision control) |
| `mtl` | 0.5 | 0 (writer-label-only control) |
| `cppl` | 0.5 | 0.5 against the frozen writer teacher, correct pairing |
| `shuf` | 0.5 | 0.5 against the same teacher targets, row-permuted (negative control) |

- Labeled loss: `L1(reader, y_reader) + 0.5 * L1(writer, y_writer)` where the
  second term is active for `mtl/cppl/shuf`.
- Unlabeled loss: `L1(writer(unlabeled), teacher_writer(unlabeled).detach())`,
  weight 0.5 for `cppl/shuf`; exactly zero for `ctrl/mtl` but the same forward
  pass is still executed.
- Frozen writer teacher: the same `base.pth`, a 96-step L1 readout on the 400
  writer labels only, identical recipe, then frozen. Its predictions on the
  7562 unlabeled texts are precomputed. The teacher is a separate model, not an
  EMA of the student.
- `shuf`: the 7562 teacher-target rows are permuted with seed `20261106`; text
  order, model, compute, label use and loss weight are identical to `cppl`.

## 4. Gate 0 (frozen; run before any pilot training)

G0.1 Writer signal. On the 400 fit sentences, a ridge on the **label-free**
UVR-SimCSE feature (mean-pool + L2, standardisation and alpha chosen by 5-fold
CV inside the 400) must reach Macro-CCC >= **0.15** and at least 2/3 dimensions
with CCC >= **0.10** for the writer target.

G0.2 Independence. On the 400 fit sentences, reader-writer correlation must be
< **0.90** for at least 2/3 dimensions and the mean absolute difference must be
>= **0.15** on the 1-5 scale for at least 2/3 dimensions. (A target identical to
the reader label would add no new information.)

G0.3 Teacher non-collapse. The frozen writer teacher's predictions on the 7562
unlabeled texts must have per-dimension std >= **0.02** (0-1 scale) in at least
2/3 dimensions, and finite values everywhere.

G0.4 Gradient ratio. At step 0, with the unlabeled loss weight set to 1.0, the
gradient norm of the unlabeled writer-distillation loss divided by the gradient
norm of the labeled reader L1 must lie in **[0.01, 10]**. Outside this interval
the term is a no-op or dominates; no tuning is allowed.

Any G0 failure => **NO-GO**, no teacher training beyond the G0 diagnostic, no
pilot.

## 5. Gate 1 (frozen; seed0/fold0 bounded pilot)

Decision basis: **Student Raw** (reader head, no post-processing) on the 100
outer-holdout rows, 1-5 scale, `metric_report` macro over V/A/D. Student Final
is reported too; because CPPL has no inference post-processing, Final = Raw and
this is stated explicitly. No Final-based claim is made.

Primary (both required, `cppl` vs `ctrl`):

- P1 `cppl - ctrl` Macro-MAE <= **-0.0020**
- P2 `cppl - ctrl` Macro-CCC >= **+0.0050**

Unlabeled-specific (required, `cppl` vs `mtl`):

- P3 `cppl - mtl` Macro-MAE <= **-0.0010** OR Macro-CCC >= **+0.0030**

Specificity (required, `cppl` vs `shuf`):

- P4 `cppl - shuf` Macro-MAE <= **-0.0010** OR Macro-CCC >= **+0.0030**

Non-degeneracy (both required):

- P5 no dimension has Student-Raw R^2 < **-0.10**;
- P6 no dimension has SD-ratio lower than `ctrl`'s by more than **0.03**.

All P1-P6 => **GO_CANDIDATE** (explicitly not a V2 GO; it must face the
independent three-seed V2 gate). Any failure => **NO-GO**. On NO-GO: no seeds
1/2, no five-fold, no scan of writer weight, unlabeled weight, teacher steps,
teacher target, architecture or loss; stop the candidate.

## 6. Reporting

- Macro and per-dimension V/A/D MAE, Pearson, CCC, R^2, SD ratio, mean bias.
- Student Raw for all four arms; Student Final (identical, stated).
- Deltas `cppl-ctrl`, `cppl-mtl`, `cppl-shuf`, `mtl-ctrl`, `shuf-mtl`, each
  with paired bootstrap 95% CI over the 100 holdout rows (B=10000, report only;
  the n=100 pilot is not the V2 significance gate).
- Gate-0 and Gate-1 checks in JSON.
- Teacher training loss, teacher target std, gradient ratio, chosen fixed
  weights.
- Label-isolation audit (400 fit / 100 holdout / no overlap / DEV/TEST false).

## 7. Discipline

- New worktree `Semi-Supervised-Regression-cppl`, branch `m1/cppl`; no historical
  model, baseline, prediction or checkpoint is overwritten.
- No checkpoint is saved (disk is ~3.5 GB free); only small JSON/parquet/log
  artifacts.
- Supervisor holds `/root/autodl-tmp/rankup_project/supervisor_gpu.lock`; the
  Worker does not acquire or wrap GPU commands in flock and runs them directly.
- One JSON line appended to
  `/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-comp2/outputs/auto_search/run_history.jsonl`
  for Gate 0 and one for the pilot, each with id, timestamp, command/config
  hash, status, exit code, metrics and artifact paths.
