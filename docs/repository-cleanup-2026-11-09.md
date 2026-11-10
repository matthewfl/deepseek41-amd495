# Repository cleanup — 9 November 2026

The performance investigation is paused and its useful evidence is preserved.
Cleanup reduced **59 worktrees to one** and **73 local branches to two**:

- `develop`: the consolidated maintained source and performance documentation.
- `master`: the earlier stable presentation/qualification branch, unchanged.

The single checkout is `~/ds41-adaptive-runtime`. Experimental branches were not
merged wholesale: many contain rejected or unqualified code. Their tips remain
recoverable from an archive rather than cluttering active branch lists.

## Archive and preservation

Archive directory: `~/ds41-archives/performance-2026-11-09/`.

- `repository.bundle`: verified self-contained Git bundle of every pre-cleanup ref.
- `branches-before.txt` and `worktrees-before.json`: exact original names/tips/status.
- `working-files.tar.gz`: modified, untracked and ignored experiment files,
  including the two dirty worktrees; all 209 archived entries were checked.
- `working-files-manifest.json`: original paths, archive paths and file hashes.
- Per-worktree binary patches, removal receipts and removed-branch inventory.

Every worktree HEAD was checked reachable from the bundled refs. Dirty and
untracked status was rechecked before removal. The 58 removed checkouts were
removed through Git after backup, then their 71 experiment branches were deleted.
The old `develop` tip is also preserved in the bundle; current `develop` points
to the maintained performance work, not the earlier research archive branch.

Models, prepared artifacts, benchmark datasets, frozen runtime modules and raw
profiles were retained. They are useful for later comparisons and were not
silently deleted to reclaim space. Historical scripts and receipts may name old
absolute worktree paths; those are historical provenance, not currently available
checkouts. Restore only a needed branch if an old reproduction requires it.

## Recovering one experiment

For the unfinished native-rocBLAS host:

```sh
cd ~/ds41-adaptive-runtime
git fetch ~/ds41-archives/performance-2026-11-09/repository.bundle \
  refs/heads/bench/current-prep-packet:refs/heads/research/native-rocblas-resume
git worktree add ~/ds41-native-rocblas-resume research/native-rocblas-resume
```

That tip is `fe0a18ac`. It contains the unreviewed host and runner; recovery is
not permission to execute it. Local compiled artifacts remain under
`~/.cache/ds41-runs/native-rocblas-gu-q1219-v1/`.

Use the branch inventory to recover other experiments one at a time. The working
files tar preserves changes that had never been committed; inspect its manifest
and extract into a separate directory before applying anything to maintained code.

No inference or performance process was started by cleanup. No vision work was
implemented. See [performance handoff](performance-handoff.md) and
[vision preparation](vision-integration-handoff.md).
