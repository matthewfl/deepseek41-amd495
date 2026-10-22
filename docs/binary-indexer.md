# Binary shortlist for the DS41 history indexer

This experimental path uses a binary shortlist inside the existing history
indexer. It does not replace attention, change the local window, or reduce the
final number of selected compressed-history entries. The original scorer remains
the default until broader quality and performance qualification justify changing it.

## Execution

For each eligible decode or speculative-verification query, the engine:

1. Packs each original 128-dimensional FP16 indexer key into 128 sign bits and
   one FP32 mean-absolute scale (20 bytes per key).
2. Reuses the existing WMMA scorer's tile layout, expanding the packed signs
   to ±1 in shared memory. Queries use the original post-QAT FP16 transport,
   just as in the reference scorer. Each head's dot product is ReLU-clipped,
   multiplied by its signed head weight and reduced; the positive mean-absolute
   key scale multiplies the resulting FP32 score. Factoring this scale outside
   the ReLUs preserves the approximate scoring formula. There is no additional
   INT8 query quantization in the final implementation.
3. Selects an oversized approximate shortlist.
4. Computes the original FP16-key indexer scores only for those candidates,
   using the existing scoring kernel and original post-QAT queries/head weights.
5. Selects the final 512 logical history IDs from the reranked candidates.
   Normal attention then reads the corresponding original KV representations.

Reranking cannot recover a reference winner missing from the shortlist. This is
an approximate model execution mode, even though shortlisted scores use the
original numerics. Recall of the reference top-512 set and generated-token quality
are distinct measurements.

## Scope and state ownership

The first implementation covers one through five query columns, including MTP
verification. Wide prefill batches continue to use the existing exact scorer.
The layer producing candidate blocks also remains exact when its full score
vector is required; downstream readers retain the original candidate-block
eligibility restriction. Visibility masks and logical-to-physical row mappings
remain part of selection.

Packed keys are regenerated once per executed graph and shared by its query
columns. This intentionally avoids a second persistent cache needing separate
append, eviction, rollback and prefix-restore protocols. Both packing traffic and
its kernel time belong in the cost of this implementation. Original FP16 keys
remain resident. The term binary describes the key approximation, not the
precision of the complete computation.

All packing, selection, IDs and temporary sorting buffers are graph-owned GGML
allocations. Inference uses the backend stream and performs no host shortlist
selection or disk reads for this feature. Existing model state and attention KV
are unchanged. Successful graph executions, including replay, update diagnostic
counts for binary queries, approximate key/query pairs, rerank pairs, packed rows
and exact fallbacks.

## Manual selection

In a normal manual-launch TOML configuration:

```toml
[model]
indexer_lookup = "binary"  # "exact" is the default and disables this feature
indexer_candidates = 16384
```

The public candidate range is 512 through 16,384. An unsupported shape or a
history no larger than the shortlist retains the original scorer. Unsupported
backends retain exact execution. No background service or automatic launch is
installed.

## Reproducible whole-model measurement

Run each mode separately, with no other GPU workload or heavy build overlapping:

```sh
python3 tools/qualify_indexer.py --mode exact \
  --output ~/.cache/ds41-runs/indexer64k-exact
python3 tools/qualify_indexer.py --mode binary --candidates 16384 \
  --output ~/.cache/ds41-runs/indexer64k-binary
```

The runner uses gdb, the shared GPU lock, 32 CPU threads, MTP, binary vocabulary
lookup in both modes, two configured slots and one active request. It measures a
complete uncached 65,536-token prompt with 128 outputs, followed by continued KV
reuse and 64 outputs. Each inference request has a ten-minute limit. Startup,
warmup and optional tensor capture are outside the reported cold/continued
measurement intervals. Results include speculative acceptance, committed output
counts, cached tokens, binary execution evidence, source/library hashes and
process memory/IO snapshots. Clean shutdown is required.

An opt-in `--capture-indexer DIRECTORY` arms a real-input tensor capture only
**after** the throughput requests, then makes a separate diagnostic continuation.
That diagnostic is excluded from throughput comparisons. Ordinary runs do not
enable the capture hook.

The implementation and its measured results must be read together: faster
isolated scoring does not establish improved whole-model TPS, and a short set of
real query captures does not establish broad quality preservation.

## Measured outcome

See [64K results and component profiling](binary-indexer-results.md). The final
real-input pipeline is 0.460 ms versus 0.242 ms for the original scorer plus
selection. A 16K shortlist recovers 500/512 selections on one captured query.
Whole-server measurements show higher TPS with changed speculative acceptance;
they do not establish a kernel speedup or broad quality preservation. Exact
indexer mode remains the normal default.
