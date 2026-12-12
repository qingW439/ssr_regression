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
