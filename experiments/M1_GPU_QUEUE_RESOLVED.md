# GPU queue resolution

- 2026-12-01 02:34 `rankup3d b1000 s0f1` was reported FAIL with rc=0: the validator hard-coded
  `n_train=200/n_hold=50` (250 protocol). Artifact is valid; validator now uses protocol counts
  (800/200 for 1000, 400/100 for 500). No retraining was needed.
- 2026-12-01 02:42 three `b500` RankUp adaptation runs failed before launch because the output
  directory did not exist; they were rerun successfully at 03:00.
- `rankup3d b250 s0f2 rc=1` in the failure log is from the pre-checkpointing attempt; it was
  rerun successfully with activation checkpointing and passes `lb250_status.py`.
- All 250 (60/60), 1000 main (45/45), 1000 RankUp dev3 (3/3) and 500 RankUp adapt dev3 (3/3)
  artifacts pass the strict validator.
