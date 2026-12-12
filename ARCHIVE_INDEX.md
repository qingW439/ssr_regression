# WQ history archive index (2026-12-12)

This branch (`archive/wq-history`) is the frozen history worktree. It is based on
`research/m1-paper-gate` @ `728332c` and is not an active research branch.

## Active branches after cleanup

| Branch | Role |
|---|---|
| `research/wq-m1` | First-innovation formal research; EmoBank frozen, dataset2 future |
| `archive/wq-history` | This history archive |
| `rankup-reproduction` | Original-method reproduction |

## Archived branch heads

| Original branch | HEAD | Archive tag |
|---|---|---|
| research/m1-paper-gate | 728332c | archive/m1-paper-gate-20261212 |
| research/m1-clean-rebuild | f37f94b | archive/m1-clean-rebuild-20261212 |
| research/m1-vad-representation | dd1d4a7 | archive/m1-vad-representation-20261212 |
| research/m1-supervisor-gate | f0b3769 | archive/m1-supervisor-gate-20261212 |
| research/m1-v2-interface-audit | e330dab | archive/m1-v2-interface-audit-20261212 |
| wq-main | 69f155d | archive/wq-main-20261212 |
| research/wq-compare | 27a5816 | archive/wq-compare-20261212 |
| research/wq-formal | 76f0acc | archive/wq-formal-20261212 |
| research/wq-compare-round12 | 054e7e9 | archive/wq-compare-round12-20261212 |
| research/wq-dataset2 | 9df83a5 | archive/wq-dataset2-20261212 |
| archive/m1-* aliases | same as research/m1-* | preserved by above tags |
| rankup-reproduction | b5b1747 | active branch + archive/rankup-reproduction-20261212 |

All existing research tags are preserved. The complete object store was bundled to
`06_Management/git_backup/ssr_regression-all-20261212.bundle` (reachable refs) and
`06_Management/git_backup/ssr_regression-all-unreachable-20261212.bundle` (all 33 unreachable
commits; verify both with `git bundle verify`).

## Removed worktrees

Old worktrees were moved to `05_History/archived_worktrees_20261212/` and their
working directories are preserved; their Git registration was removed only after
the archive tags and bundle were verified.
