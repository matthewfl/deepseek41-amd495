# Runtime boundaries

Everything needed to build the implementation lives in this repository. Model
weights, generated quantization artifacts and local build outputs are data, not
tracked source. A sibling repository or old build is never selected at launch.

## Serving and execution

`tools/server.py` validates one immutable configuration, resolves repo-local
build paths and initializes the private AMD495 executor defaults. The native
`ds41-server` process owns HTTP, scheduling, model state and its background
workers. Python is the launch/configuration boundary, not a second inference
server. The included C++ HTTP implementation is under `runtime/src/server`.

The executor under `runtime/src/deepseek4` builds and runs the existing graph and
maintains numerical KV state. The modified GGML dependency supplies operations,
codecs and GPU kernels; it is compiled here, not loaded from an external checkout.
The upstream internal `luce::` namespaces remain to avoid an unrelated ABI rewrite.

## Experts and idle refinement

`adaptive_mixed_registry.h` declares the registry interface and owned state.
`expert_registry_worker.cpp` handles background loading/retirement;
`expert_registry_policy.cpp` handles journals, ranking and pressure decisions;
`expert_registry_publication.cpp` handles ready publication and completion leases.
`expert_registry_memory.cpp` owns admission and pressure/reserve transitions;
`expert_registry_quality.cpp` owns candidate verification/rollback;
`expert_registry_maintenance.cpp` owns sampler/worker coordination and metrics;
`expert_registry_lifecycle.cpp` owns orderly worker shutdown and teardown.
`adaptive_hot_policy.h` ranks active upgrades.
`expert_sample_worker.h` and `expert_maintenance_bridge.cpp` connect observed
activations to the CPU worker. `expert_quantizer.cpp`, `expert_candidate_eval.cpp`,
`expert_sample_candidate.cpp` and `expert_candidate_store.cpp` implement codecs,
evaluation and persistent candidate artifacts. The quantization implementation
is one CMake library, linked into the native process and CPU tests.

A runnable resident baseline remains available while a worker prepares a better
version. The owner publishes complete ready versions between transactions;
GPU completion and leases govern retirement. Inference must not acquire an expert
from disk in the ordinary path. Engram disk lookup is a separate source of I/O.

Each expert codec defines its input quantization and output accumulation boundary.
KV representation is independently owned by attention. A change of expert codec
does not require recoding KV or multiplying the number of FFN rows.

## Checkpoint initialization

`tools/prepare_checkpoint.py` owns the preparation transaction: a validated catalog,
official tokenizer/Engram metadata, native conversion, and checkpoint-identified
artifact publication. The converter is built here as `ds41-checkpoint-converter`.
It produces the compact expert encodings consumed by the executor, preserves
BF16 and native FP8 projections, and leaves Engram payloads disk-backed. Completed
tensors can be resumed; a durable completion receipt bridges final model rename
and manifest publication. Existing artifacts require matching provenance and
identity. Explicit legacy imports are never silently selected.

`tools/build_catalog.py` and `runtime/src/checkpoint/expert_store.cpp` supply
bounded source inspection/read components. `tools/checkpoint_metadata.py` implements
the official tokenizer normalization and Engram hash layout without executing
Python files from the model checkpoint. Preparation dependencies are pinned in
`tools/preparation-requirements.txt`; the server's inference process does not need
those Python packages.

Official conversion and integrated startup have completed real-model qualification.
See STATUS.md (archived: `docs/STATUS.md`) for that evidence; converter unit tests alone do not
prove that the complete model serves correctly.

## Memory and state

Pinned owners, the mandatory workspace bank, independent expert payload owners
and GPU completion leases account for physical lifetime. Ordinary host pressure
must release optional upgrades before baseline coverage. Severe-pressure baseline
eviction and recovery have separate integrated evidence in STATUS.md (archived: `docs/STATUS.md`).
Reserving memory is not proof that a buffer is pinned, a feature is executing or a resource was freed.

The optional expert allowance follows kernel telemetry instead of a fixed public
cache-size configuration. The bank accounts for promised execution workspace
before it is materialized. Unused MTP memory is reserved during an explicit
transition when the draft is requested, rather than permanently unavailable to
the rest of the server.

`VmmBaselineCatalog` supplies background demand restoration and temporary group
leases. The GGML evaluator invokes the demand provider before expert operations;
a fully resident roster takes the fast path without reading routing IDs back to
the host. Exceptional demand waits for the needed groups. Leases outlive the GPU
operation, and reclamation requires a drained execution boundary. Integrated
pressure and demand/recovery evidence is recorded in STATUS.md (archived: `docs/STATUS.md`),
with the scope of combined active-pressure attribution stated explicitly.

Serial continued requests can retain a logical alias of the live numerical KV
state. An unrelated request invalidates the alias before overwriting the cache;
no second full-context buffer is needed. Expert upgrades do not rewrite KV or
create a per-sequence precision ledger. Speculative rollback must discard
provisional KV/output/samples. MTP/paged owner-freeze behavior is covered by
component and serving qualification;
see [concurrent MTP](concurrent-mtp.md) and STATUS.md (archived: `docs/STATUS.md`) for its scope.
