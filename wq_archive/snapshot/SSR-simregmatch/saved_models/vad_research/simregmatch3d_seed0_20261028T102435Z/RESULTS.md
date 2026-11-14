# SimRegMatch-3D seed0 admission result: NO-GO

AutoDL RTX 4090; branch `vad-m0-simregmatch-3d`; HEAD `acd1b63206d769b21c5855c2a58d39f3dfea66ed`. All five 160-step runs finished with launcher exit code 0. `tests.log`: 49 passed, one preexisting Aim/SQLAlchemy warning. `check_only.log`: TRAIN 500/7562, DEV 1000, P1 and split SHA256 verified. No TEST used.

| Arm | Best step | Best DEV Macro-MAE [1,5] | Step160 Macro-MAE | Best V/A/D MAE |
|---|---:|---:|---:|---|
| E0 supervised_only | 128 | 0.175543305 | 0.177197617 | 0.183508 / 0.183136 / 0.159986 |
| E1 consistency_only | 128 | 0.176051633 | 0.178050802 | 0.184797 / 0.183691 / 0.159666 |
| E2 calibration_only | 160 | 0.177863066 | 0.177863066 | 0.187529 / 0.184037 / 0.162023 |
| E3 filtering_only | 128 | 0.175746616 | 0.178710428 | 0.183850 / 0.183688 / 0.159702 |
| E4 simregmatch_full | 128 | 0.175878406 | 0.176963949 | 0.185710 / 0.181980 / 0.159945 |

E4 minus matched E0: +0.000335101 macro MAE (worse). E4 minus E3: +0.000131789 (worse). E4 minus E2: -0.001984660 (better). Relative to E0, E4 V worsened +0.00220229, A improved -0.00115563, D improved -0.00004136. These are seed0 differences, not claims of stable effects.

The semi-supervised arms have nonzero head gradient from unlabeled loss. E4 mean scaled unlabeled head-gradient norm is 0.00185002; its mean retained fraction is 0.93609 and mean normalized calibration magnitude is 0.0147849. It visited all 7562 unlabeled TRAIN IDs. Its training-loop duration is 43.4 s and peak PyTorch allocated GPU memory 6.68 GiB, versus E0 12.9 s and 2.38 GiB. E0 DEV trajectory at all six evaluation steps is numerically identical to the historical P2 seed0 control.

The precommitted GO gate fails because E4 does not beat E0 or E3. No seed1/2, M2, or tourism application run is authorized by this result. Keep this negative result and do not add new modules.

Artifacts: `comparison.json`, per-arm `summary.json`, `run_config.json`, `training_history.csv`, `dev_metrics_history.json`, `dev_metrics_best.json`, `model_best.pth`, `model_last.pth`, and logs. `code_diff.patch` is the real `git diff e45575d..acd1b63`; `commits.txt` records commits. The feature commit `f1e0ff1` is pushed to GitHub. The AutoDL runner commit `acd1b63` is local and one commit ahead of origin because AutoDL lacks GitHub push authentication.
