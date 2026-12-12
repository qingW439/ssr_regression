# Clean EmoBank protocol builders (archived)

Recovered from `/tmp` on 2026-12-12. They were executed on 2026-12-02 to produce
`01_EmoBank/data/emobank_protocol_v2_clean` (clean_v1): 7860 eligible text groups,
1860 labeled candidates, 6000 fixed unlabeled texts, nested 250/500/1000 budgets,
3 seeds, 5 outer folds and 4 teacher groups.

Files:

- `build_clean_protocol.py` — actual clean_v1 builder.
- `make_train_only.py` — builds the official TRAIN-only source CSV.
- `dryrun_clean_counts.py` — count dry-run used before the build.

| File | SHA256 |
|---|---|
| build_clean_protocol.py | 6cfc4459a7da9c980e518f63b7c5239e89420a55d9f56e14ec5910c2d64bc3d0 |
| make_train_only.py | 13a34bffad318d29ff2ec913313dff5a7ba1bbf3f2bc813d6f11f3a3fdfa305a |
| dryrun_clean_counts.py | e36ea8263a476b4ac6b513d5f7ed48f834c41076494ab8eed7deed77a0e56711 |

The scripts are archived verbatim. Their hard-coded paths predate the 01–06
relocation (`rankup_project/data/...`). They are **not** current execution entry
points; do not rerun them, because the current frozen data is authoritative and a
rebuild would need a separate output root and revalidation.

The older `make_lb250.py`, `make_lb250_pool.py`, `make_lb1000_pool.py` and
`make_lb1000_protocol.py` used the old `emobank_processed` / `m1_v2_assets`
protocol and were moved out of the formal branch; see
`docs/history/MOVED_FROM_WQ_M1_20261212.md`.

## Current isolated entries

`prepare_emobank.py` accepts `--raw`, `--dev`, `--test`, `--work-dir`, and `--output`; `--check` validates the frozen clean_v1 parameters and path boundaries without writing data. A real run creates TRAIN-only input in the work directory and invokes the archived builder unchanged. The builder performs normalization, grouping, conflict removal, DEV/TEST overlap removal, nested budgets, folds, teacher groups, and file hashes. It requires a new empty output directory under the independent work directory.

`train_uvr_clean.py` is the byte-preserved source recovered from `/tmp` (SHA256 `691a9ad47e3cdae5c27d6a4a621544b01a69680c1867986e6d32fa3b5d6d6f7d`). `train_uvr.py` is the current path-compatible entry. Supply `--data`, `--base-model`, `--work-dir`, and `--output`; `--check` performs CPU parameter, path, and corpus ID checks. The frozen recipe is one epoch, batch 64, lr 3e-5, temperature 0.05, max length 128, weight decay 0.01, seed 20261105. A real run writes its own log, access trace, and initialization manifest in an independent work directory. No UVR training was run during this archive update. The source-to-existing-weight identity remains partial; see `manifests/emobank/UVR_PROVENANCE.json`.

Example CPU checks (set each variable to a real current path):

```bash
python tools/data/prepare_emobank.py --raw "$RAW_CSV" --dev "$DEV_PARQUET" --test "$TEST_PARQUET" --work-dir "$WORK" --output "$WORK/emobank_protocol_v2_clean" --check
python tools/data/train_uvr.py --data "$FROZEN_DATA" --base-model "$ROBERTA_BASE" --work-dir "$WORK" --output "$WORK/uvr_clean" --check
```

Remove `--check` only when intentionally building new artifacts in the independent work directory. Formal asset paths are read inputs only.
