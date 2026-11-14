# M1 candidate pre-registration: UG-DRO (Unlabeled-Group Distributionally Robust Optimization)

> Written and frozen **before** any UG-DRO Gate-0 metric, cluster fit, or pilot
> optimizer step. The sha256 of this file is recorded in every run and in
> `outputs/auto_search/run_history.jsonl`. Thresholds below are not changed after
> seeing results. Task: RESEARCH_0018. Date: 2026-11-06 (Asia/Shanghai).
> Worktree: `/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-gdro`,
> branch `m1/gdro`, from `8cd2a34`.

## 0. One-line hypothesis

The 400 fold-0 labelled sentences do not cover all regions of the EmoBank
affect manifold. Clustering the **6,657 unlabeled SimCSE sentence
representations** into 8 groups (label-free) and training the 400-label
regression head with **group DRO** (exponentiated-gradient reweighting toward
high-loss groups) will improve the under-covered regions enough to raise
macro-CCC by at least **+0.0050** without losing more than **0.0020** macro-MAE,
relative to an otherwise identical uniform-weight pure-supervision control. A
random-group arm with exactly the same group sizes but permuted membership must
not reproduce the gain.

This is a GO-B-style target (CCC gain with MAE non-inferiority and R² not
materially worse), not a claim of a large MAE gain.

## 1. Why this is a new candidate (not a repair)

Every previous M1 candidate used one of: an external affect lexicon
(LAWS/LexRank/ZSPA), a teacher or pseudo-label
(JACF/ACLDP/P0/CPPL/PLQ), a ranking/ordinal signal
(RankUp/ARC/ORDRANK), a graph/contrastive/smoothness/mixup/representation-
geometry objective (VCC/ASC/FGRC/LRC/VAT/RMSC), a masked-token or InfoNCE
objective (AMTM/JSR/DAPT/FSCV), text augmentation or generation (APA),
adjacent/document context (ASC/CxT/DAWS), a feature anchor (UFA),
distribution alignment/variance calibration, annotator-variance weighting, or
semi-supervised PCA truncation.

UG-DRO uses a **different unlabeled information source**: the *group structure*
of the unlabeled corpus, obtained by k-means on frozen SimCSE representations.
It uses a **different training signal**: a group-robust reweighting of the
supervised L1 loss. It does **not**:

- create pseudo-labels, soft targets, a teacher, or a ranking target;
- add a contrastive, reconstruction, consistency, smoothness, mixup, or
  representation-geometry loss;
- match the prediction marginal or variance to any target;
- use any external lexicon or any label of an unlabeled sentence;
- read DEV or TEST;
- tune ARC weight, learning rate, layer decay, K, η, or the number of steps.

## 2. Label budget and isolation

- Sentence budget is unchanged: the same 500 TRAIN sentences of `lb500_s0`,
  split by the fixed `outputs/p0/fold_manifest.json` fold 0 into 400 fit / 100
  fold-out.
- The **400 fit labels only** are used for supervised training, for the ctrl
  uniform loss, and for the DRO group losses.
- The 100 fold-out labels are loaded only after all predictions are frozen, to
  compute the final metrics and the paired bootstrap. They are never passed to
  the model, optimizer, group assignment, cluster fit, or calibration.
- The 6,657 unlabeled sentences are the sorted intersection of the three
  lb500_s{0,1,2} `train_ulb` id sets (ids sha256 recorded). Their hidden EmoBank
  labels are never read. Their **text/features** define the 8 cluster centroids.
- DEV and official TEST are not read by any script.

## 3. Fixed data, features and clusters

| Item | Fixed value |
|---|---|
| encoder for clustering | frozen `pretrained/roberta-base-simcse` (the component-1 UVR-SimCSE encoder) |
| feature | RoBERTa mean-pool over attention mask, then L2-normalize, 768-d |
| pool | 400 fold-0 fit sentences + 6,657 unlabeled sentences |
| clustering | `sklearn.cluster.KMeans(n_clusters=8, n_init=20, random_state=20261106)` on the 6,657 unlabeled features only |
| labelled group assignment | nearest centroid (Euclidean) of the 400 fit features |
| rare-group merge | while any group has < 10 labelled fit samples, merge the smallest such group into its nearest other group by centroid distance; repeat; G' ≤ 8 |
| random-group control | fixed permutation `numpy.random.default_rng(20261106).permutation` of the 400 labelled group labels, preserving exact group sizes |
| holdout | 100 fold-0 sentences; never clustered, never used to choose K or centroids |

No cluster count, feature type, or merge rule is selected using any label or
any holdout metric. K=8 is fixed a priori (about 830 unlabeled sentences per
group and roughly 50 labelled fit sentences per group before merging).

## 4. Models and arms

Shared base: `RobertaVADRegressor` (RoBERTa encoder + dropout 0.1 +
`Linear(768,768) -> GELU -> Linear(768,3)`), initialized from
`pretrained/roberta-base-simcse`, exactly the component-1 base architecture.

All arms use the **same initialization, data order, batch size, optimizer,
learning rate, step count and readout**; only the loss weighting differs.

| arm | base-training loss (1600 steps) | readout (96 steps) |
|---|---|---|
| `ctrl` | mean L1 over the 64 labelled samples (uniform) | pure L1, lambda=0 |
| `dro` | group-DRO weighted L1 over the 8 (or merged) labelled groups | pure L1, lambda=0 |
| `rand` | identical DRO update, but group labels are the fixed random permutation | pure L1, lambda=0 |

Fixed base recipe: AdamW, lr **1e-4**, weight decay **0.01**, batch **64**,
1600 steps, grad clip 1.0, `set_seed(0)`, labelled-loader generator
`31_000`. This is the exact recipe that produced the frozen component-1
`outputs/simcse_e0/seed0_fold0/base.pth`; the `ctrl` arm is trained in the same
process as a matched reproduction/control.

Fixed readout recipe: AdamW, lr **5e-6**, weight decay 0.01, batch **16**, 96
steps, generator `17_000`, pure L1. This matches the existing 96-step
`sup96` readout.

### DRO update (fixed, no tuning)

For groups \(g=1..G\):

- initialize \(q_g = 1/G\);
- maintain an EMA of each observed group's mean L1:
  \(e_g \leftarrow 0.9 e_g + 0.1 L_g\) (initialized at the first observation);
- every step update \(q_g \leftarrow q_g \exp(\eta e_g)\), renormalize,
  clamp to \([1/(4G),\,4/G]\), renormalize;
- \(\eta = 0.05\);
- the training loss is \(\sum_g q_g L_g / \sum_{g \in \text{batch}} q_g\)
  over groups present in the batch.

The `ctrl` arm uses \(q_g = 1/G\) fixed and no group computation. The `rand`
arm uses the same update with the permuted group labels. No η, K, lr, step or
clamp value is tuned.

## 5. Evaluation

- Student **Raw**: predictions after the 96-step pure-supervision readout, no
  post-processing. This is the primary training-mechanism result.
- Student **Final**: the established VRR post-processing only, applied
  identically to all arms: kNN calibration with k=20, tau=0.1, alpha=0.4,
  c0=0.3 on the final encoder features, centering at the unlabeled-prediction
  mean, then `eval_scale=1.2`. This is reported for completeness and is **not**
  used to claim that the training-side mechanism beats the control.
- Metrics: the project `metric_report` convention, per dimension V/A/D and
  macro, on the 100 fold-out sentences, 1-5 original scale for MAE (×4).
  Report MAE, RMSE, Pearson, SRCC, CCC, R² and SD ratio.
- Paired bootstrap over the 100 fold-out samples, B=10,000, fixed seed
  20261106, for ΔMAE and ΔCCC 95% CIs.
- No DEV/TEST metric is computed by the pilot. DEV is not read.

## 6. Frozen Gate-0 checks

G0.1–G0.3 must pass before any optimizer step. G0.4–G0.5 are run after the
matched `ctrl` arm has been trained and before any `dro`/`rand` optimizer step;
a failure there stops the candidate without training the DRO arms.

- **G0.1 corpus/feature integrity.** 6,657 unlabeled ids equal the sorted
  three-seed intersection; ids sha256 matches the recorded value; 400 fit ids
  and 100 holdout ids are disjoint; all features finite; pooled L2 norm in
  [0.99, 1.01].
- **G0.2 cluster coverage.** After merges, 6 ≤ G' ≤ 8; every group has ≥ 10
  labelled fit samples and ≥ 100 unlabeled samples; no group holds > 40% of the
  labelled fit samples.
- **G0.3 label isolation.** The cluster fit reads no labels and no holdout
  rows. The 100 holdout labels are not loaded by Gate 0. DEV/TEST are not read.
- **G0.4 group-loss signal.** Using the trained `ctrl` arm's predictions on the
  400 **fit** sentences (in-sample, diagnostic only), the spread
  max_g(mean L1_g) − min_g(mean L1_g) must be > 0.0005. If all groups have
  essentially the same loss, DRO has no signal and the candidate stops.
- **G0.5 DRO sanity.** A 30-step dry run of the q update on the trained `ctrl`
  model must produce a non-uniform q (max q > 1.05/G) while keeping all q
  finite and within the clamp. No optimizer step is taken in this dry run.

Any Gate-0 failure => **NO-GO** with no DRO-arm optimizer step (G0.1–G0.3
failures stop before any training; G0.4–G0.5 failures stop after the matched
control, which is recorded as a diagnostic run).

## 7. Frozen pilot gate (seed0 / fold0 only)

Let `dro`, `ctrl`, `rand` be the three arms. Raw macro metrics are primary.

- **P1 MAE non-inferiority:** `dro − ctrl` Raw Macro-MAE ≤ **+0.0020**.
- **P2 CCC gain:** `dro − ctrl` Raw Macro-CCC ≥ **+0.0050** and the paired
  bootstrap 95% CI lower bound > **0**.
- **P3 R² non-inferiority:** `dro − ctrl` Raw Macro-R² ≥ **−0.0100**.
- **P4 group-specificity:** `dro − rand` Raw ΔMAE ≤ **−0.0010** OR
  Raw ΔCCC ≥ **+0.0030**.
- **P5 no severe per-dimension degradation:** no `dro` per-dimension Raw
  R² < **−0.10**, and no `dro` per-dimension SD-ratio drop > **0.03** vs
  `ctrl`.

**All five must pass for GO_CANDIDATE.** Any failure => NO-GO. Per the task
discipline: no seeds 1/2, no five-fold, no K/η/lr/step scan, no post-hoc
threshold change.

## 8. What a positive result would and would not mean

A GO_CANDIDATE means only that the unlabeled-derived group structure plus DRO
is worth testing on seeds 1/2 and the other folds under the frozen protocol.
It does not establish M1; the full three-seed five-fold OOF, Student Raw/Final,
matched-control and E0* comparisons are still required. A NO-GO means this
specific information source/training signal is closed and must not be repaired
by tuning K, η or the loss scale.

## 9. Artifacts and history

Every phase appends a JSON line with id, ISO timestamp, command/config hash,
status, exit code, metrics and absolute artifact paths to
`/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-comp2/outputs/auto_search/run_history.jsonl`.
No historical model, baseline, prediction or checkpoint is overwritten. The
pilot writes no 478 MB base checkpoint; it records the model-state hash and the
prediction files, because `/root/autodl-tmp` has about 1 GB free.
