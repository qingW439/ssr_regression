# Clean EmoBank protocol builders (archived)

Recovered from `/tmp` on 2026-12-12. They were executed on 2026-12-02 to produce
`01_EmoBank/data/emobank_protocol_v2_clean` (clean_v1): 7860 eligible text groups,
1860 labeled candidates, 6000 fixed unlabeled texts, nested 250/500/1000 budgets,
3 seeds, 5 outer folds and 4 teacher groups.

Files:

- `build_clean_protocol.py` — actual clean_v1 builder.
- `make_train_only.py` — builds the official TRAIN-only source CSV.
- `dryrun_clean_counts.py` — count dry-run used before the build.

The scripts are archived verbatim. Their hard-coded paths predate the 01–06
relocation (`rankup_project/data/...`). They are **not** current execution entry
points; do not rerun them, because the current frozen data is authoritative and a
rebuild would need a separate output root and revalidation.

The older `make_lb250.py`, `make_lb250_pool.py`, `make_lb1000_pool.py` and
`make_lb1000_protocol.py` used the old `emobank_processed` / `m1_v2_assets`
protocol and were moved out of the formal branch; see
`docs/history/MOVED_FROM_WQ_M1_20261212.md`.
