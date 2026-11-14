# WQ experiment archive — 2026-11-14

## Current status

**Source, configuration, per-sample results and reports are committed and verified. Large assets are prepared and hashed on AutoDL but have NOT been uploaded.**

The user selected SOURCE AND RESULTS ONLY for this run. The 184 planned large assets (~89.9 GB), including full checkpoints, numeric caches and Git history bundles, are deliberately NOT uploaded. Their inventory and hashes are retained for a separate future decision. The current GitHub repository is public. No original AutoDL file has been deleted.

## Contents already in this branch

- `snapshot/`: 25,945 experiment source/configuration/result files, preserving paths relative to `/root/autodl-tmp/rankup_project`.
- `desktop_reports/`: final research reports, phase reports and cleanup audit records.
- `snapshot_manifest.json`: byte counts and SHA-256 for the complete source/result snapshot.
- `repositories.json`: original source commits, branches and uncommitted changes.
- `asset_manifest.json`: PLANNED checkpoint/cache archive; asset URLs are not yet verified.
- `data_manifest.json`, initialization configs and `rankup-pip-freeze.txt`: retained data and environment provenance.
- `history_scan.json`: credential-pattern audit of reachable research-history blobs (PASS).

Formal 60/60 student checkpoints, corrected RankUp-v2 references, input data, runtime and all original weights remain on AutoDL. Invalid-v1 files are historical implementation evidence, not valid baselines.

## Restore

Use `restore_archive.py --list` to inspect planned asset groups. Downloads require verified URLs after the large-asset upload completes. Once available, use `--family FAMILY --destination PATH`; full SHA-256 is checked before a new destination is installed. Numeric cache bundles preserve original relative paths.

`source_archive_receipt.json` records source verification. There is no completed large-file upload or checkpoint restore test in this source-only run. Prepared local files alone are not proof of a completed off-host backup.
