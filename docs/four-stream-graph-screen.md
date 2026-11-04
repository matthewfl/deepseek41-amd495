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
