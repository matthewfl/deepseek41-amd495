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
