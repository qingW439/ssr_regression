# M1_FINAL_CLEAN_REBUILD — stage report (2026-12-02)

Status: **IN PROGRESS / BLOCKED BEFORE FORMAL GPU RUN**
No formal clean-protocol GPU experiment has been started.

## Stage 1 — safe stop: PASS

- Maintenance markers active: `m1_v2_final/SUPERVISOR_STOP`, `MAINTENANCE`.
- Supervisor state: `MAINTENANCE`, auto restart disabled.
- V2 runner/core/supervisor/watchdog/CPU monitor: stopped.
- GPU training process count: 0; GPU lock: FREE.
- The last active stage (`lb500_s0_f1_raw` RankUp-3D) was allowed to finish;
  core/runner were then terminated at the stage boundary. No mid-training kill.
- Acceptance: `m1_v2_final/MAINTENANCE_STATE.json` → `accepted: true`.

## Stage 2 — archive V2 pre-clean: PASS

- Archive: `legacy_runs/protocol_v2_preclean_20261202/`
- Protocol tag: `LEGACY_PRE_CLEAN_PROTOCOL`
- Files: 338; bytes: 45,178,403,589; SHA256 verified: **PASS**
- Archived: all V2 student/teacher/fused/H-U/P-CE/RankUp artifacts, OOF,
  result.json, logs, configs, state/audit/failure records, and old UVR-v2
  weights + INIT_MANIFEST + ACCESS_TRACE.
- Old V2 data protocol directory remains untouched.
- No old V2 result is copied into the new clean namespace.

## Stage 3 — V1 experiment spec: DRAFT / SCOPE BLOCK

- Draft: `docs/V1_EXPERIMENT_SPEC_FINAL.md`, `experiments/V1_EXPERIMENT_SPEC.json`.
- Main recipe and H-U point-teacher definition recovered.
- Blocking: T-HS/HDT-D formal status disagreement; AAN/SUP-6/UUL-6 weights
  missing; RCUS status unknown; HPL source port needs audit.
- No guess-inclusion of dev-only/metrics-only candidates.

## Stage 4 — clean EmoBank protocol: PASS

Output: `data/emobank_protocol_v2_clean/`

| Item | Value |
|---|---:|
| Official TRAIN rows | 8062 |
| Official DEV/TEST rows | 1000 / 1000 |
| Unique normalized TRAIN texts | 7950 |
| Conflict groups removed | 71 (183 rows) |
| DEV text-overlap groups removed | 13 |
| TEST text-overlap groups removed | 7 |
| Eligible groups | 7860 |
| Public unlabeled pool | **6000** |
| Labeled candidate pool | **1860** |
| Budgets | 250/500/1000, nested per seed |
| Outer folds | 5, V-quartile, `20261201+seed` |
| Teacher groups | 4, `20261201+100*seed+fold` |

`ACCEPTANCE_TESTS.json`: **PASS** (ID disjoint, text disjoint, DEV/TEST disjoint,
6000 unique unlabeled, nested budgets, complete folds).
TEST labels were never read.

## Stage 5 — clean UVR: PASS

Output: `pretrained/roberta-base-uvr-clean/`

- V1 unsupervised SimCSE recipe: NT-Xent, temp 0.05, AdamW lr 3e-5, wd 0.01,
  1 epoch, batch 64, max_len 128, seed 20261105, grad clip 1.0.
- Corpus: clean 6000 pool only; 94 optimizer updates.
- Weight SHA256: `a4c4cca789ed8f960e610aa7b75c98cc7517fd335e1dac56945ecc7aae80306c`
- Corpus ID SHA256: `451ee062764558d2a5cbdd8e9b9c6d638ab86b179d00cf7dd7bdc502e29662d2`
- Access trace: 6000/6000 IDs, one visit each; no labels/DEV/TEST.
- Manifest: `pretrained/roberta-base-uvr-clean/INIT_MANIFEST.json`.

## Not started

- V1 code port/clean-path adaptation (stage 6).
- Full test/smoke matrix (stage 7).
- Formal clean 500 → 250 → 1000 queue (stage 8).

## Why formal run is blocked

The V1 matrix definition cannot be finalized without guessing: the authoritative
V1 formal report and the registry/asset matrix disagree on T-HS/HDT-D, and several
formal-comparison candidates have no recoverable weights. Starting a GPU matrix
before resolving this would violate the task's prohibition on inventing the V1
experiment list.
