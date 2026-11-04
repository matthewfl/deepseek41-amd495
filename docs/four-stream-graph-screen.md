# Four-stream map and indexer component checks

Ordinary gathered decode now uses the same invocation-local shared page-map
owners as speculative verification when `LUCE_DS41_SHARE_PAGED_MAP_INPUTS=1`.
Each invocation still reconstructs and validates physical page identities.
Sharing is restricted to at most five rows, without hybrid or legacy history
buckets, and requires matching compression ratio and source capacity. No KV,
compressor, observation journal or cross-invocation page identity is shared.

The maintained `ds41-gpu-shared-paged-decode` fixture uses four independent slots,
fragmented page tables and eight decode rounds with random model-free weights.
It compares shared-map and mapped-bucket policies against the legacy exact
policy. Logits and persistent KV/compressor state match exactly. With two layers
of matching geometry, map entries fall from 5,180 to 2,590. Existing mapped
buckets retain two compressor-phase graph families rather than eight exact
families over this stable bucket interval. A bucket boundary can temporarily
require an additional family. [Fixture output](evidence/four-stream-graph/shared-decode.txt)
records the exact comparisons and dispatch counters.

The direct-paged indexer screen now accepts
`DS41_INDEXER_SCREEN_CONTEXT=131072`; its default remains 65536. The maintained
screen checks all scores bit-for-bit, finite outputs, top-512 ordering,
partial-page future isolation, actual host dispatch and arbitrary-map fallback.
The complete 128K run covers ratios 1/2/4, q1 through q5 and full/partial tails.
[Raw results](evidence/four-stream-graph/indexer-128k.txt) show, for full tails:

| Ratio | Queries | Generic mapped ms | Direct paged ms |
| --- | --- | --- | --- |
| 1 | 1 | 1.1330 | 0.1178 |
| 1 | 4 | 3.9589 | 0.5493 |
| 2 | 1 | 0.3890 | 0.0542 |
| 2 | 4 | 1.6225 | 0.2141 |

These are 20-iteration GPU-event averages after three warmups on gfx1151.
The q4 screen uses a common mapped history and is not a distinct-slot attention
implementation. Its work scales roughly with query count. The screen measures
the scorer only, excluding top-k, MLA attention, dense projections, FFN and
host graph work; component ratios do not establish serving throughput.

Reproduce from the repository root using an existing HIP build:

```sh
DS41_INDEXER_SCREEN_CONTEXT=131072 flock ~/.cache/ds41-gpu.lock \
  python3 tools/check_indexer_direct_paged.py \
  --reference-build build/server --output /tmp/ds41-indexer-128k
cmake --build build/server --target ds41-gpu-paged-mtp-target
ctest --test-dir build/server -R '^ds41-gpu-shared-paged-decode$' --output-on-failure
```

The CTest runner obtains the GPU lock itself. The four-slot fixture also enables
direct paged indexing and requests eager replay under a 4 GiB synthetic bank,
with separate 256 MiB ordinary and 256 MiB replay platform allowances. Actual
direct-dispatch counters must increase. Its random-weight registry has no VMM
baseline catalog, so it must report `missing_resident_lease` and refuse replay.
This explicitly checks the production ownership guard; it does not qualify
four-stream whole-model capture/replay. That requires an admitted resident VMM
baseline and observed capture/replay counters in the serving workload.

## Metadata node counts at full model geometry

The optional `ds41-bench-four-stream-graph-nodes` harness authenticates the
prepared target metadata against the checkpoint catalog, describes four distinct
slots and calls `deepseek4_size_paged_verification`. It initializes no GPU and
reads no weight or Engram payload. Exact-target fast flags and mapped buckets
are enabled. At configured contexts 131,072 and 401,408, both near 131K and at
the final context positions, the 40-layer graph contains **7,220 nodes in the
non-emitting phase and 7,592 in the emitting phase**. There are 40 typed adaptive
FFN nodes. [Raw metadata output](evidence/four-stream-graph/metadata-node-counts.txt)
includes every sampled position.

These are ggml metadata nodes, below the existing 8,192-node eligibility bound;
they are not HIP captured-node counts. One ggml operation can submit several
HIP operations. The public sizing path retains the full-logit output topology,
whereas q4 binary-greedy serving builds four separate vocabulary operators;
the measured graph is therefore not an exact captured serving graph inventory.
Static weight mirrors and shared input owners can also change production
topology. The CPU-buffer arena estimates are 256,509,248 bytes at 131K and
381,945,152 bytes at the end of 401K. They are not HIP arena or scratch admission
proofs: the estimator explicitly reports incomplete kernel scratch because it
requires a local aligned HIP buffer type. No replay bounds are changed.

Build this optional harness with `DS41_BUILD_BENCHMARKS=ON`, then run:

```sh
build/server/ds41-bench-four-stream-graph-nodes \
  /path/to/prepared-target/model.gguf /path/to/state/checkpoint.sqlite
```

## Real weights with synthetic zero KV

`ds41-bench-synthetic-decode` loads the actual model with the ordinary backend
initializer and configured 401,408-token, four-slot cache. It replaces prompt
prefill with an explicitly synthetic diagnostic seed: zero raw/compressed KV
and compressor state, exclusive pool-owned pages, and the last 64 repeated
per-slot tokens in the Engram history. The gathered graph derives compressed
frontiers from each absolute position. HC is formed normally from each input
embedding rather than stored in a separate persistent seed. The diagnostic
does not create a model-produced prompt or certify generated-text quality.

The harness reuses the existing test/benchmark friend seam without changing
production visibility. It refuses a cache with active sequences, takes the
normal execution-admission/foreground lease, obtains separately admitted pinned
staging, and runs the production gathered begin/commit observation transactions.
Pool handles and physical pages remain exclusive through completion; cleanup
drains the backend before releasing them. No sequence-engine calls run alongside
the direct gathered diagnostic. Allocation, readiness or execution failures end
the diagnostic. The tiny `ds41-gpu-synthetic-paged-seed` fixture compares three
short seeded q4 rounds against four independent q1 calls and requires exact
logits and persistent state, correct Engram history, rejected active-cache
reseeding, private pages and fully released pool ownership.
The [recorded tiny fixture](evidence/four-stream-graph/synthetic-seed.txt) passes
with zero error in the logits and exact persistent-state equality.

Build the optional benchmark target, then use an existing prepared model and a
four-stream AR config with capacity 401,408 and chunk 2,048:

```sh
python3 tools/profile_synthetic_decode.py --config /path/to/four-stream.toml \
  --model /path/to/prepared-target/model.gguf \
  --position 131072 --warmup 8 --rounds 16 \
  --sdk /path/to/rocprof-sdk --output /path/to/new-diagnostic-directory
```

The launcher reuses the maintained production environment, starts under GDB,
and holds `~/.cache/ds41-gpu.lock` through the application and SDK lifetime.
With an SDK, selected regions include only measured decode rounds after warmup,
with kernel, HIP and marker traces. Missing requested controls fail before model
initialization. Each round reports diagnostic milliseconds, component timers,
direct-paged dispatch and actual replay counters. The manifest records the
scope and command. These timings are not synthetic serving TPS and are not
comparable to a model-produced prompt's routing, state, token distribution or
acceptance rate. Without `--sdk`, the same harness provides uninstrumented
diagnostic timings with the same synthetic-history limitation.

The first SDK run loaded the real model and completed eight warmup plus sixteen
measured four-row rounds without prompt prefill. It recorded 71,168 kernel
dispatches in the selected measured regions. Mean diagnostic wall time was
201.383 ms per four-row round, including 184.108 ms in the compute boundary.
All 768 expected direct-paged indexer launches executed over 24 rounds. SDK
profiling deliberately selected `host_diagnostic_capture` eager execution
(24 fallbacks, zero captures/replays); this trace cannot measure live replay
throughput. The artifact is
`/home/llm-server/ds41-benchmarks/four-stream-128k/synthetic-profile-v1`.
[Compact results](evidence/four-stream-graph/synthetic-profile-summary.json)
retain the component means, counters and trace-row count; full kernel, HIP and
marker traces stay in the benchmark artifact rather than the source tree.

## Independent-slot attention kernel prototype

The mapped WMMA kernel now accepts optional per-query raw-KV and compressed-map
strides. Their defaults are zero, preserving every existing shared-history
call. No production graph selects independent maps in this prototype commit.
The private-kernel screen compares four q1 pipelines with one q4 pipeline,
including selected-row sorting and visibility bounds, split5 WMMA attention,
and the final split reduction. Head grouping remains one, matching the measured
serving configuration; query reduction and row ordering are unchanged.

All four queries use distinct fragmented physical page maps, distinct raw
histories, per-query compressed visibility and independently shuffled top-512
selections. The screen requires bit-exact q1/q4 outputs, rejects an intentionally
wrong common-map shortcut, perturbs one slot to verify isolation, and checks
that every input remains unchanged. It covers 64K/128K contexts and compression
ratios one/two. Timings use twenty GPU-event samples after warmup, both with warm
data and a 64 MiB read/write eviction pass before each timed sample. The eviction
pass is excluded from the event interval.

[Maintained screen results](evidence/four-stream-graph/independent-attention-prototype.txt)
show approximately 2.0–2.1× improvement with warm inputs and 2.2–2.3× after the
eviction pass. This is a model-free read-only attention component measurement;
it does not qualify a production graph's cache mutation or replay lifecycle,
and does not establish whole-model throughput.

```sh
python3 tools/check_independent_paged_attention.py \
  --reference-build build/server --output /tmp/new-independent-attention-screen
```

The helper compiles with the existing native HIP flags and libraries without
rebuilding them, then obtains the shared GPU lock for the screen.


## Qualified production q4 graph integration

The ordinary gathered graph now selects independent-slot attention by default
when four distinct admitted slots have 127 raw-history rows, top-512 selection,
equal compressed-map bucket capacity, a shared canonical compressed cache and
consecutive private map planes. Each lane retains its own query, raw history,
selection, visibility mask and map. Compression writes and indexer reads retain
the original graph order. The typed HIP contract requires 64 heads, WMMA,
head-group one and split five. Same-slot MTP and every ineligible shape keep
the previous path. `LUCE_DS41_INDEPENDENT_PAGED_ATTENTION=0` is an internal A/B
kill switch; no additional launch setting enables the qualified path.

The maintained `ds41-gpu-independent-paged-attention` target test exercises the
actual graph builder over eight rounds, fragmented maps and unequal positions.
It finds four named typed attention nodes across two cached parity graphs and
compares logits and all raw/compressed/index/compressor state bit-exactly with
the q1 fallback. A short-history peer proves eligibility falls back exactly.
[Graph evidence](evidence/four-stream-graph/independent-attention-graph.txt)
records the result. This small whole-model fixture correctly refuses replay
without a resident model lease; its counters are not capture evidence.

The separate `ds41-gpu-independent-attention-replay` fixture owns all of its
small tensor buffers, admits its scratch arena and supplies the corresponding
resident owner. Its actual typed HIP graph captures once and replays four
times with zero fallbacks while changing queries, maps, masks and top-k inputs.
All six outputs match four q1 oracle operations bit-exactly. It also rejects a
malformed map layout and disabled WMMA support.
[Replay evidence](evidence/four-stream-graph/independent-attention-replay.txt)
records three captured HIP nodes. The existing same-slot synthetic 64K q1–q5,
ratio-one/two retained/cancel/continuation suite remains exact with this backend
([regression evidence](evidence/four-stream-graph/independent-attention-same-slot-regression.txt)).
These tiny tests qualify graph selection, isolation, state and replay, rather
than whole-model performance; the component timing above remains the available
speed measurement.

## Externally frozen MTP cohort graph

`deepseek4_paged_cohort_step` is a separate typed entry. Its caller supplies the
canonical manifest, current authenticated registry freeze, admitted per-slot
rollback mappings and distinct layer-major journal image region. The ordinary
gathered entry and constructor retain their five-row limits. The cohort branch
uploads explicit identities into its own graph input; it never reads the legacy
five-row array, begins another transaction, or commits the caller's transaction.
Completion is recorded once after compute and readback. Cached graphs retain
mapping owners but never retain the active freeze lease.

State copies use `snapshots.destination(global_row)` for physical slot/local
prefix addressing, including mixed widths. The typed FFN constructor uses its
separate 12-row scratch layout, six routes per row, complete sampling tail and
ALL N cumulative journal images. Ordinary FFN/prefix bounds stay unchanged.
Existing mixed-codec arithmetic is reused; shared/router projections use bounded
column parts. Attention remains chronological q1 for repeated slots.

`ds41-gpu-paged-mtp-cohort-graph` uses random production embedding/FFN geometry,
two layers, fragmented page tables, unequal positions, ratios one/two and a
random nonzero 64-way Q8_0 vocabulary matrix. It compares the actual cohort graph
with independent per-slot q1–q3 executions: logits, features, argmax, complete
cache planes and intermediate per-slot state images. It rejects a forged freeze,
requires untouched physical/state rows to remain byte-identical and validates
ALL N images through the production journal merger.

Q12 matches all payloads exactly. Q8 and mixed widths (3,2,1,3) retain identical
argmax with logits NMSE 5.32e-5/6.90e-5 and features 2.16e-5/2.53e-5 respectively.
Maximum observed cache-plane NMSE is 1.10e-3; snapshot NMSE is below 1e-4. Test
limits are 1e-4 for logits, 5e-5 for features and 1.5e-3 for floating state. These
limits do not relax identity, freeze, page ownership, untouched rows, image
layout or journal counters. This is tiny synthetic-weight qualification, not a
model-quality or serving-throughput claim.

Optional fixture-only captures localized the first difference: layer-zero
attention contexts agree, then inverse tail RoPE differs by at most 2.98e-8.
One Q8_0 output-A group amplifies this to 7.90e-6 and output-B to 6.63e-5,
consistent with a quantization boundary. Packing grouped inputs did not change
the result and was removed. Retaining debug boundaries changes allocator/fusion
choices, so final qualification disables them. Reproduce that diagnostic with
`DS41_COHORT_CAPTURE_BOUNDARIES=1`; production does not compile its instrumentation.

The metadata estimator accepts explicit `inputs.cohort` and builds the same
typed topology without payload execution. The fixture's F16 HC matrix
`[20480,24] x F32[20480,8]` lacks existing dense kernel-pool coverage and correctly
reports an incomplete proof. Admission must reject that estimate; a complete
production envelope and owner admission remain separate requirements.


[Final cohort evidence](evidence/four-stream-graph/cohort-graph.txt),
[arithmetic boundary diagnostic](evidence/four-stream-graph/cohort-arithmetic-boundaries.txt)
and [ordinary q4 regression](evidence/four-stream-graph/cohort-q4-regression.txt)
retain the outcomes. The boundary diagnostic intentionally stopped at its old
strict-equality assertion; the final production-topology run passes separately.

```sh
DS41_COHORT_GRAPH_TEST=1 python3 tools/run_gpu_test.py build/server/ds41-gpu-paged-mtp-target
```


The engine `cohort-sampling` selector mixes one top-k8 sampled request with
three greedy requests, using a random nonzero 64-way Q8_0 head. It verifies
valid tokens, finite features, consumed positions, accepted/proposed counts,
and exact per-expert retained-row journal increments across mixed widths,
authority resets and unequal drain. Both draft modes pass; the sampled stream
uses ten distinct tokens. This exercises full-logit transport for the sampled
request without requiring an exact stochastic sequence. The tiny head uses the
exact vocabulary path, so this does not establish binary-head lane dispatch.
[Compact evidence](evidence/four-stream-graph/cohort-mixed-sampling.txt).
