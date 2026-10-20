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
  from the active source tree. The owned adaptive/resource code now follows a
  consistent formatter configuration. Removed the inherited application test/build routes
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

## Source selection and remaining boundaries

The source migration is not the entire cleanup. The native build now has one fixed AMD495 source list, the factory selects only
DS4.1, and launch profiles, multi-model dispatch and the experimental CLI have
been deleted. Unused Qwen3/Qwen4Exp/Gemma application implementations and the old
reference CPU cache/codec/FFI were removed. Remaining work is to replace internal
experimental flags with explicit
per-runtime configuration/capability dispatch. The large registry now has separate worker, policy and publication implementation
files; all 14 moved method bodies have matching lexical tokens, and the native
server plus all GPU fixtures link successfully. Memory, quality, maintenance and lifecycle implementations now also have named
source files. The additional 32 moved methods retain identical lexical bodies.
The native model options now contain only backend and HTTP configuration; stale
CLI override state, cluster startup and automatic alternate-device launch paths
were removed. Keep one owner for each allocation, idempotent shutdown and bounded
nonfatal worker error handling.

Retained GPU fixtures now have explicit CMake registration and a separate GPU
label. The one operator timing harness is a separate optional benchmark target,
not a correctness test. Clean-build verification must ensure no removed
path is required and no stale artifact is masking missing source. A source move
or a passing codec fixture is not proof of model throughput or output quality.


## Unused implementation removal

The current HTTP link map used 114 of the 180 native translation units. The 66
unused units were removed from the target, then the server, all 14 GPU fixtures
and the operator harness linked successfully. Compiler dependency records and
textual include reachability were used to retain required shared headers.
159 unused native source/header files were then deleted, including alternate
backend/daemon, cluster-launch, unrelated draft and old radix-cache code. The
legacy type107-only adaptive loader entry was also removed: the current server
has one mixed-precision expert registry path. The converter is built only through
the root project, not a second standalone CMake entrypoint.

No execution algorithm, quantization arithmetic or active inference kernel was
changed by this removal. Deleted tracked code remains recoverable from Git.
