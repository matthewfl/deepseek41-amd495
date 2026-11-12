# How the runtime reached its measured speed

The maintained implementation combines a compact resident expert baseline with
specialized gfx1151 kernels and lower dispatch overhead. The measured endpoint
is [17.0245 decode tokens/s and 506.34 prefill tokens/s](benchmarks.md). These are
whole-server observations. Component gains from different workloads cannot be
added together, and speculative acceptance changes independently of kernel time.

## Read fewer expert and vocabulary bytes

Every expert has a compact baseline: IQ2_XXS gate/up matrices and Q2_K down
matrices. The GPU mixed-FFN operator chooses the best resident version of each
routed expert. Paired gate/up and specialized down kernels avoid a general
framework's repeated dequantization and intermediate dispatch. Native expert
upgrades arrive asynchronously and publish at transaction boundaries.

The output head has 129,280 rows of 5,120 BF16 values. Its full matrix is about
1.324 GB. The default head scans an approximately 83 MB binary representation,
selects 1,024 candidates and reranks their original BF16 rows. Independent
verification queries share packed-weight reads; dependent draft steps remain
sequential. This is a deliberate approximation, documented in
[vocabulary lookup](vocab-lookup.md), not a claim of universal shortlist recall.

Small-query native MXFP8 projections use the specialized vector path rather than
padding a few queries into a large matrix-multiply tile. Large prefill work uses
its separate matrix-oriented path. Hardware bandwidth and matrix shape matter;
using a nominally higher-throughput instruction does not guarantee a faster
small-query kernel. Expert microbenchmarks (archived: `docs/expert-matmul-microbenchmarks.md`)
record both improvements and counterexamples.

## Amortize decode work with verified proposals

The default DSpark proposal block is two, with a controller choosing verification
width two or three from measured cost and acceptance estimates. Target verification
remains strict; rejected proposals are rolled back, and only committed outputs
count toward throughput. Native BF16/FP8 draft boundaries were corrected before
controller tuning. Projected recent context is retained for reuse.

A wider three-proposal trial reached 16.70 pooled tokens/s on the same four
contexts, versus the earlier two-proposal result of 16.84. More proposals do not
necessarily compensate for a wider and more expensive verification round. The
qualified result follows exact map construction and replay-signature improvements;
its different acceptance trajectory prevents isolating one end-to-end cause.

## Reuse graphs while preserving ownership

CPU graph templates retain stable shapes and input storage. A separately admitted
HIP replay cache avoids repeated target-kernel launches when the exact graph
signature, resident expert lease, addresses and backend state qualify. Its six
executables share bounded node, metadata and opaque-memory allowances. Unsafe or
unsupported cases execute eagerly. Completion, cancellation and retirement are
part of the correctness contract.

Read-only page maps are shared within a verification invocation. Topology buckets
permit graph reuse without caching stale page identities across rollback or COW.
The latest constructor walks freshly validated physical pages and fills their
contiguous compressed-row ranges instead of dividing every history-row index.
At 64K, its standalone CPU screen reduced combined ratio-one/two preparation from
0.828 to 0.033 ms for two lanes and 1.252 to 0.176 ms for three. All fields match
the prior constructor in 3,000 randomized cases; the synthetic 64K GPU fixture
also passes. Map implementation and reproduction (archived: `docs/paged-map-blockwalk.md`).

Replay signatures remain reversible and compared byte-for-byte. Buffered writes
and SIMD zero-byte masks reduce host serialization work without replacing proof
with a probabilistic hash. Immutable BF16 norm weights have admitted exact F32
mirrors, eliminating repeated constant casts while preserving original values.

## Keep storage and state off the critical path where possible

Engram tables remain on NVMe. Batched asynchronous readers and known-token
read-ahead overlap disk work with eligible GPU prefixes. Required I/O still has
to finish before its data is consumed; asynchronous read time is not an additive
GPU-time saving. Ordinary inference uses resident experts while better versions
load in the background. Existing KV and prefix checkpoints support continued
requests. These are separate state owners.

Pinned memory prevents swapping inference state. Linux pressure and physical
admission govern resident upgrades and retirement. Logical buffer size, virtual
address space and a successful isolated kernel are not substitutes for physical
accounting or complete server measurement.

## Lessons from rejected experiments

Lossless seven-bit MXFP8 dictionary packing saved 9.2% of sampled weight bytes but
made representative q2/q3 kernels 9.5%/12% slower: decoding overhead outweighed
bandwidth savings. Fewer registers did not reliably improve complete FFN or
projection pipelines. Popcount query-bitplanes and additional vocabulary bits
also failed to outperform the maintained scan at the tested recall.

Profile the actual execution mode. Per-node system-trace observers can disable
replay; such a trace is useful diagnostic evidence but cannot measure normal
replay dispatch overhead. Confirm actual captures/replays and clock alignment
before interpreting host gaps.

The full investigation, retired sources and original measurements are preserved
on `develop`. See archive access (archived: `docs/archive/README.md`). Future candidates belong in
[the roadmap](roadmap.md), not unvalidated default switches.
