# Current PREP packet: next profiling discriminator

The fresh execution-graph review found no duplicated foreground FFN, shared branch or complete attention pass. Existing overlap and materialization controls do not establish a large new saving. The latest lightweight profile still combines369s of projections/indexer/attention into one graph span, so the next experiment attributes that actual packet before proposing another rewrite.

## Workload and metadata

Measure2048 query rows starting at129024 and ending exactly131072, with native cache capacity131072. Use absolute layer8 (KV/index source) and layer9 (consumer of source8), separately. The frozen checkpoint descriptor at `docs/evidence/prefill-dot-budget/descriptors.json` explicitly sets ratio2 for both layers. Seed64512 compressed history entries before the packet. Do not use the loader's4/128 fallback or confuse a top-k512 fixture switch with populated history.

Preserve production shapes and dispatcher types: MXFP8 main projections/index query, BF16 compressor/key/index-projection/norm weights, F32 HC coefficients/base/scale/sinks. The maintained random fixture's Q8_0 matrices and F16 HC coefficients are not equivalent dispatch coverage. Deterministic finite nonzero synthetic payloads are acceptable; they do not establish model quality or production cache behavior. Retain the declared40-layer metadata/source maps, aliasing valid immutable unused-layer weights rather than allocating a full model. A bounded six-expert registry is permitted only because PREP performs no foreground FFN; label that scope.

## Execution and ownership

Call the existing `deepseek4_prepare_adaptive_prefill_layer` with its real layer-major band, boundary transports, pinned pre-coefficients, active bank generation and phase workspace. Keep canonical residual, selection carrier, HC coefficients and version lease alive through their existing consumers. Layer9 requires a valid source8 selection carrier from an untimed layer8 preparation; restore the independent layer9 residual afterwards. These layers have no Engram, so this experiment cannot explain the separate Engram diagnostic.

Snapshot and restore every mutated cache payload, compressor state, position/count and selection carrier outside timed repetitions. Repeating PREP without restoration changes the workload. Check outputs and state deltas against the first untraced execution: collapsed activations, split/coefficients, canonical residual, selections and cache counters. Check all immutable weights, ownership retirement and workspace refunds.

## Measurement gates

First obtain the real graph/workspace sizing receipt; a4–8GiB envelope is only a planning estimate. Reuse frozen GGML/vendor code and compile only the new host fixture. Before GPU execution, review exact types, layer/source identities, history counts, argument/owner lifetimes and source/runtime hashes.

Run bounded untraced complete-packet timings and one short kernel/API trace under the shared GPU lock and GDB. Record graph node identities, operation/types/shapes/bytes, kernel families, host/API gaps and allocation highwater. Avoid recursive capture/replay, warmup or restoration inside timing. Preserve raw trace scope and tracing overhead; these unit results must not replace four-stream fresh end-to-end TPS.

Select any implementation only after this profile identifies a concrete cost and a plausible complete-operation saving. The1000TPS goal remains open; this is a diagnostic, not a throughput improvement.
