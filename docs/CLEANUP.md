# Consolidation scope

The product is `ds41-adaptive-runtime`. It owns HTTP serving, execution,
quantization, expert loading and background refinement. This replaces the earlier
proposal to make a separate Lucebox worktree the product.

## Changes made

- Imported current native source at `4cacc9e` into `runtime/`, including HTTP,
  GPU operations and idle quantization. Third-party notices are preserved.
- Included the exact rocWMMA headers and pinned JSON dependency used to build;
  removed build-time downloads and dependencies on sibling source/build paths.
- Replaced competing launch recipes with `scripts/serve.sh` and one strict TOML
  schema. Historical shell feature overrides do not leak into that configuration.
- Replaced the old root experiment build with a root server build, a shared
  quantization library, bounded checkpoint core and registered CPU tests.
- Removed the alternate Python inference/HTTP engine, one-off probe implementations,
  historical flag recipes, 108 MB of raw records and chronological status dumps
  from the active source tree. Removed the inherited application test/build routes
  for unrelated models; current fixtures live under the root tests directory.
- Build outputs live below `build/`; local state/artifacts are ignored. No model,
  shared model environment, user checkpoint or baseline binary was deleted.

## Recovery and provenance

Before removal, Git history was bundled and the working source/evidence was
archived and read back successfully. On this host it is at
`~/llm-lab/archives/ds41-consolidation-2026-10-20/`:

- `adaptive-before-cleanup.bundle`: all original Git branches/history.
- `adaptive-working-tree.tar.zst`: original source plus untracked evidence,
  excluding the Git database, generated build trees, model cache and environment.
- Old local build trees and the retired Python reference environment were moved alongside the archive.
- `native-import-manifest.json`: hashes of imported native source before cleanup.

This archive is optional historical recovery material, not a build/runtime
input. Git history also preserves the removed documents and source. The original
native checkout and unfinished WIP worktrees remain untouched for comparison.

## Remaining cleanup

The source migration is not the entire cleanup. Next, make the internal native
build and factory DS4.1-only, remove irrelevant launch profiles and inherited
public CLI switches, and replace internal experimental flags with explicit
per-runtime configuration/capability dispatch. Split the large mixed registry by
storage/publication, policy and maintenance ownership without changing execution
semantics. Keep one owner for each allocation, idempotent shutdown and bounded
nonfatal worker error handling.

Retained GPU fixtures need explicit CMake registration and labels; they must not
run as CPU tests or benchmarks. Clean-build verification must ensure no removed
path is required and no stale artifact is masking missing source. A source move
or a passing codec fixture is not proof of model throughput or output quality.
