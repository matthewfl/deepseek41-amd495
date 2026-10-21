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

## Functional work remains separate

Cleanup does not complete automatic initial quantization from the official
checkpoint, restore the staged-prefill work reduction, qualify concurrent HTTP
serving/pressure recovery, qualify learned expert updates, or finish MTP. Those
are implementation and integration tasks, explicitly listed in [STATUS.md](STATUS.md).
The launcher now connects official-checkpoint preparation and reuse to native
startup; newly prepared full-model serving still needs qualification. Explicit
prepared-model imports are a compatibility path. The launcher does not silently
substitute a historical model or binary when startup fails. Shared graph/scoring helpers and private executor tuning switches
remain only where the retained implementation references them; they are not
alternative public serving configurations.
