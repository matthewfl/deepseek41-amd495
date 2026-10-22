# Standalone project cleanup

The active project is `~/ds41-adaptive-runtime`. This repository owns the native
HTTP server, execution, expert storage/publication, quantization and idle worker.
There is one root build, TOML configuration and manual launch path. No sibling
checkout or historical executable is selected by the launcher.

## Delivered source changes

- Integrated the current Lucebox-derived HTTP/execution code and modified GGML
  source, preserving third-party provenance and licenses.
- Included pinned rocWMMA and JSON headers; removed build-time downloads and
  references to old worktree/build locations.
- Removed the alternate Python inference server, historical launch recipes,
  one-off experiments, raw records and competing status notebooks.
- Reduced native launch options to the supported DS4.1 configuration and removed
  launch profiles, multi-model routing, cluster startup and obsolete CLI state.
- Split registry implementations into worker, policy, publication, memory,
  quality, maintenance and lifecycle source files. Forty-six moved method bodies
  retained their lexical tokens; ownership fields and execution order were kept.
- Used the native link map to remove 66 unused translation units from the build.
  Dependency/include analysis then allowed deletion of 159 unused source/header
  files, including unrelated backends, alternate daemons/drafters and old cache code.
- Removed the type107-only adaptive loader alternative. The current adaptive
  loader uses one compact-baseline/mixed-precision registry path.
- Removed the converter's second standalone CMake entrypoint. The root project
  builds the converter and the shared quantization implementation.
- Registered CPU tests and optional GPU fixtures separately; kept the operator
  timing harness out of correctness tests. Builds do not execute GPU fixtures or
  benchmarks. Server and GPU fixtures share an explicit exclusive launch lock.
- Archived and retired the six remaining old native worktrees from home. Their
  presence no longer suggests a second current serving project.

## Verification at consolidation

This table records the cleanup checkpoint, before subsequent feature work.
Current test counts, model runs and remaining acceptance are in [STATUS.md](STATUS.md).

| Check | Result / scope |
| --- | --- |
| Native server | Built and linked from this repository |
| Native CLI/configuration | Pass; removed modes rejected without loading a model |
| CPU tests | 18 targets pass, including actual codec/artifact and memory-lifetime fixtures |
| Optional GPU fixtures | All 14 build/link; not executed |
| Operator harness | Builds; not executed |
| Fixed native build refactor | Arithmetic/compiler definitions matched the previous configured build, including a fresh cache |
| Isolated Git source archive | Native configuration, configuration-schema check, clean CPU build and all 18 CPU targets pass outside the checkout |
| External source dependency check | Fresh native cache contains no original checkout, old worktree or lab-source paths |

No model run, HTTP service, GPU fixture, benchmark, tuning campaign or new
quantization algorithm was executed or implemented during cleanup. Build outputs
and local model-derived state are excluded from source control. The source-only
archive check also excludes Git history, local caches and old build outputs.

## Preserved history and recovery

Historical material is under `~/llm-lab/archives/ds41-consolidation-2026-10-20/`:

- `adaptive-before-cleanup.bundle` and `adaptive-working-tree.tar.zst` preserve
  the original control/reference repository and untracked evidence.
- Old build trees and the retired reference Python environment were moved there.
- `native-import-manifest.json` records the imported source before refactoring.
- `native-worktrees/` contains verified full archives, binary patches, source
  identities and a verified native Git-history bundle. This includes unfinished
  paged-reuse and causal-cone work and the preserved old fast binaries.

These are optional historical recovery artifacts, never build/runtime inputs.
Deleted tracked source is also recoverable through this repository's Git history.
The upstream comparison checkout under the lab is historical, not the product.

## Repository consolidation, 2026-10-22

`master` now contains the completed runtime and profiling work through `1e0f3be`.
It was created from the previous `main` tip and fast-forwarded to the completed
`decode-first` history. Experimental branches were not indiscriminately merged.
All 104 previous local branch names and 12 extra linked worktrees were retired;
the repository has one active checkout and one local branch, `master`.

Before removal, all linked worktrees were checked for uncommitted and untracked
files. A verified Git bundle preserves the original branch tips and detached
worktree tips. An additional archive preserves ignored source, script and
configuration files from the retired worktrees. Recovery material is at:

`~/llm-lab/archives/ds41-repository-cleanup-2026-10-22T140736Z/`

Its `README.md` provides restore commands; `manifest.json` records the original
branches and worktrees. These archives are recovery material, never runtime
inputs. The active checkout's model weights, local configuration, build outputs,
state and benchmark/profiling evidence were retained.

The [documentation index](README.md) now separates current operating and design
documents from historical development plans. [STATUS.md](STATUS.md) summarizes
completed features, measured performance and qualification limits. The previous
long status log and MTP development plans remain under [archive/](archive/README.md).
The earlier consolidation checks above describe their dated checkpoint, not the
current feature boundary. No runtime behavior was changed by this repository
cleanup.

Verification for this cleanup: all 74 checks in the CPU-only build pass;
`scripts/serve.sh --check` validates the local configuration; relative Markdown
links and `git diff --check` pass. The recovery bundle was verified again after
retirement. No GPU benchmark or service was started.


## Matrix campaign worktrees, 2026-10-22

The subsequent matrix investigation used three temporary worktrees. Selected
changes and positive/negative measurement reports were integrated on `master`.
After checking that each worktree was clean, their original branch tips and
ignored probe sources were archived to
`~/llm-lab/archives/ds41-matmul-2026-10-22/`. The branch bundle was verified before
retiring all three worktrees and branch names. Detailed experiment artifacts
remain under `~/.cache/ds41-runs/matmul-*`; they are not serving dependencies.
