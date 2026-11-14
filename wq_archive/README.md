# WQ experiment archive — 2026-11-14

This archive preserves experiment source, configurations, split manifests, per-sample predictions, reports, numeric caches, and selected complete checkpoints. Original AutoDL files are retained.

- `snapshot/` preserves paths relative to `/root/autodl-tmp/rankup_project`.
- `desktop_reports/` contains the final research reports and cleanup audit records.
- `asset_manifest.json` maps every archived model/cache to a Release asset and its full SHA-256.
- `repositories.json` records source commits, branches, and uncommitted changes. Git bundles preserve both original repository histories.
- `data_manifest.json` records retained input data; the original data and runtime remain on AutoDL.
- Formal 60/60 student checkpoints and corrected RankUp v2 references remain on AutoDL and are not part of the cold-checkpoint offload set.
- `ARC_BUG_V1` checkpoints are invalid historical implementations, never valid competitive baselines. Closed pilot assets are archived as negative research evidence.

## Restore

Use `restore_archive.py --list`, then `--family FAMILY --destination PATH`. Downloads are checked against full SHA-256 before replacing a destination file. Numeric cache archives preserve original relative paths. Large assets are not stored as ordinary Git blobs.

Archive completion and verified asset URLs are recorded in `archive_receipt.json` after upload. No host originals are deleted by this archive task.
