# Investigation archive

`master` contains the maintained runtime, public documentation and selected
qualification evidence. `develop` preserves the complete pre-public-cleanup tree
at `2e2fff1`, including chronological reports, raw component results and retired
standalone experiment sources. No model payloads are tracked on either branch.

Inspect an archived file without changing the current working tree:

```sh
git show develop:docs/decode17-campaign.md
git show develop:docs/measurements/current-system-profile-2026-10-24/README.md
```

Research patches under `develop:research/` preserve the unmerged HC suffix,
native MTP replay-admission and q4 vocabulary-batching prototypes. They are not
qualified production features and may require adaptation before applying them.
Old local topic branches and loose worktree files were additionally saved in a
verified Git bundle before cleanup; that machine-local recovery archive is not
a build dependency or a prerequisite for reading the published project.
