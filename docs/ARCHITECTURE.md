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
The moved method bodies retain their original execution order. `adaptive_hot_policy.h` ranks active upgrades.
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

## Checkpoint initialization gap

`tools/build_catalog.py`, `runtime/src/checkpoint/expert_store.cpp` and the included native converter
provide source reading/conversion components. Initial quantization is not yet a
single server startup transaction. The converter's current representation and
the adaptive executor's expected compact representation differ. Consolidation
must not hide that gap by selecting an old prequantized model automatically.

The eventual initialization path is: validate official checkpoint → generate and
validate initial expert artifacts within the same project → admit resident
coverage → start serving → collect observed inputs → idle reevaluation and
requantization. Existing artifacts may be reused only after identity/format
validation. This is the architecture target; the initialization integration is
still incomplete and no new quantization behavior was implemented by cleanup.

## Memory and state

Pinned owners, the mandatory workspace bank, independent expert payload owners
and GPU completion leases account for physical lifetime. Ordinary host pressure
must release optional upgrades before baseline coverage. Severe-pressure baseline
eviction and recovery require integrated verification. Reserving memory is not
proof that a buffer is pinned, a feature is executing or a resource was freed.

KV reuse and speculative transactions must retain compatible state and expert
versions. Sampling is bounded and committed according to actual executed rows;
rollback must discard provisional observations. These contracts apply to the
stager as well as the preserved fast executor.
