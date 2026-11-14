# M1_BASELINE_REPRO_AUDIT

Status: **BASELINE_RUNNING** (Phase 1)
Protocol hash: `6602f1e3f2f40c6b`
No TEST access. No DEV model selection. Fixed final-step checkpoints.

## 1. Frozen assets

| Item | SHA256 |
|---|---|
| UVR model | `5f42264fc2e7dfe7201e4e05fde01b402ee16a10e3eaabcf67116381cddbf499` |
| seed0 labels | `c7c67afd9c62b71cc7dfd5a31e4958072805f157dc7bf92fa06d52f3ba9fb094` |
| seed1 labels | `6236c82d38617869054a10a1aed16b199d098592facd6377ec579d9eea10eca5` |
| seed2 labels | `f2db1e75ae143363cf7f77600666f04085d170e468786f82073574d9f0fb71f9` |
| seed0 manifest | `83ced6c60813c729c42d84396ef843ac2cd9ee288336c2c1869e457a733e4311` |
| seed1 manifest | `6c1ef80d38e353a07aec98bcca22c8f4b1f3dbe19817490dbd6b30b70d0f9a71` |
| seed2 manifest | `67cc11e4e131b4071c78c5f2d53c0596ee46b1115db085b4104d872ead38fabd` |
| RankUp trainer | `0c2ea272b894c21cf2d97f91f2c79212374af1c84aae351ba25c7130b35e4fe2` |
| RDA trainer | `35df6f5d31fb65cb7d1fe8be4a805cec350aaa85e3fa30d63f6c7a40fb34b414` |
| readout | `046ef22a6c37d805831ea12b97882856ba61874a8194daced9ebbb871c968295` |

## 2. Task manifest

- Total units: **45** = 3 methods × 3 seeds × 5 folds.
- Reuse: **7** = S seed0 5 folds + R seed0 fold0/1.
- New GPU units: **38** = S 10 + R 13 + R_full 15.
- RDA uses the original RDA semantics adapted per V/A/D: quantile-align the 6,657
  unlabeled pseudo-VAD predictions to the 400 labeled targets; MSE consistency on the
  strong view; warmup 0.4; weight 1.0. It is not a post-hoc rescaling.
- All units use fixed 3200/16/1e-5/WD5e-4/layer-decay0.75 and 96/16/5e-6 readout.
- Checkpoints are final-step; no epoch selection.

## 3. Reuse validation

- S seed0 five folds: 100 IDs each, labels 400/100, finite predictions, label isolation
  `dev_read=false`, `test_read=false`, overlap 0; reusable.
- R seed0 fold0/1: 100 IDs each, finite, config matches the frozen recipe; the later RRC
  commit added only an inactive path (`rrc_weight=0`), so the active b3 path is unchanged.
  Base checkpoints were not retained, so reuse is prediction-level only; no training
  continuation is claimed.
- All 7 reused units are marked `REUSE_VERIFIED`; no fabricated checkpoint.

## 4. Resource safety

- GPU: RTX 4090 24 GB; one sequential training process.
- Disk: 200 GB total, 125 GB used, 76 GB free before Phase 1.
- 38 base checkpoints ≈19 GB; readout `p1_final.pth` ≈19 GB; predictions/logs small.
- No destructive cleanup. Failed/partial directories are archived with timestamps.
- This budget fits; no `BLOCKED_RESOURCE`.

## 5. Adaptation audit

`RankUp-3D adapted`, not bit-identical to the official 1D implementation:

1. V/A/D three-dimensional output.
2. Dimension-wise pairwise ranking and pseudo-ranking.
3. Confidence threshold `p_cutoff=0.95`, temperature 0.5.
4. ARC loss ratio 0.2 labeled / 1.0 unlabeled.
5. Token-masking strong view replaces the unavailable official precomputed augmented
   corpus; this applies to every R and R_full unit.
6. RDA is implemented as 3D quantile alignment on the regression pseudo-targets; the
   original RDAHook is 1D classification and cannot be copied verbatim.
7. Frozen 96-step readout.

These differences are documented; no claim of exact official replication is made.

## 6. Completion

**45/45 units complete** (7 reuse + 38 new):

- S: **15/15** (seed0 5 reuse + seed1/2 10 new; mean MAE 0.180800 ± 0.000651)
- R: **15/15** (seed0 fold0/1 reuse + 13 new; mean MAE 0.191318 ± 0.002958)
- R_full: **15/15** (15 new; mean MAE 0.186847 ± 0.003774)

Runner status: `{"REUSE_VERIFIED": 7, "COMPLETED": 38}`.
No failed unit. Two early runner defects were fixed before production: (1) per-unit logs were
created inside the output directory, causing `FileExistsError`; logs moved outside; (2) the
readout command omitted `--data-seed`, causing seed1/2 fold-size errors; added and verified.
The retry directories preserve the failed attempts; no valid result was deleted.

All 45 OOF files have 100 rows, manifest IDs, finite predictions, and final-step
checkpoints. No DEV/TEST was read. See `M1_BASELINE_RUN_MANIFEST.json`,
`M1_BASELINE_3SEED_OOF.csv`, and `M1_BASELINE_PAIRED_COMPARISON.md`.

