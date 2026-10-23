# Exact paged map buckets

`LUCE_DS41_PAGED_MAP_BUCKETS=1` is an opt-in CPU graph reuse experiment for
long indexed DS4.1 paged decode and verification. The default remains the
exact-size map path. It changes neither the trained row selection nor the
attention precision policy. No speculative acceptance policy changes.

A direct indexed lane stores the newly emitted compressed row at its actual
chronological index, then pads the logical-to-physical map to 256 rows. Padding
contains valid dummy physical addresses. A runtime causal mask derived from the
refreshed position input excludes every padded logical column from exact indexer
scoring. The candidate-block max pooling and newest-block pin retain their
existing semantics. Selected attention reads the same visible rows in the same
order; it never attends to dummy capacity rows.

The runtime mask is necessary: the scorer's original `kv_start` op parameter is
fixed when a graph is built, while a capacity bucket spans multiple frontiers.
Position, page IDs, compressor controls and routing inputs still upload every
round. Each compressor parity has its own shape key. The post-write cache
tensors remain score/value dependencies, and prefix snapshots and learning
journals keep their original chronological ordering. Short histories retain the
existing implementation. The metadata sizing producer includes bucket geometry
and runtime mask temporaries when the option is enabled. The working-set
producer explicitly enumerates both exact and bucketed policies and takes their
componentwise maxima, so a quiescent comparison can switch either way after
startup admission. Its host-history capacity bound likewise covers both map
geometries. Individual metadata queries can select a policy explicitly without
changing the process environment.

This reuses the CPU/ggml topology and allocation. HIP graph capture remains
disabled in the supported build, and the expert demand provider independently
requires eager execution. Bypassing either restriction is outside this change.
`LUCE_DS41_PAGED_CACHE_TIMING=1` logs cache hits, CPU graph build time and combined
history preparation/build time; these diagnostic timings are not decode TPS.

## Component evidence

The pure host map fixture covers fragmented pages, ratios 1/2, q1..5, emission
parities, capacity boundaries and continued positions at 64K. The actual ggml
runtime-mask fixture reuses one allocated graph while advancing, rolling back
and continuing across 65,536 and 65,792, checking every logical column against
an integer causal reference.

The bounded random-target GPU fixture compares bucketed q1..5 verification with
independent exact-size q1 target execution, including accepted-prefix replay,
cancellation, learning journal counts, untouched peer state and continuation.
It uses synthetic persistent KV, not a prompt prefill or checkpoint-quality
benchmark. Same-bucket continuation also checks that warmed compressor-parity
graph templates are reused. All 12 long-target cases and 143 comparisons passed with bit-identical logits,
features and continuation outputs (NMSE and maximum absolute error zero). The
separately built metadata and production graph fixture passed topology/allocation
parity for q1..5 at ratios 1/2/128. These are component results, not whole-model
quality or throughput qualification.

In the two-layer random-target diagnostic, 74 bucket hits had median combined
preparation/build time 463 us, versus 1,755 us for 148 exact-size misses; median
CPU graph build time on misses was 1,306 us. This is a component measurement and
must not be scaled into a claimed whole-model speedup.

Machine-local overlay builds and evidence are under
`~/.cache/ds41-worktrees/verify17/build/overlay/`. Full-model throughput and
quality qualification are required before changing the default.

The exact-policy metadata envelope also exercises capacity-padded histories.
Such independent maximum geometry can give an earlier emitting lane a longer
post-emission map than the final lane, or place its appended current row at a
logical coordinate that the final map uses for a different physical row.
Consecutive attention uses the final map for all queries, so admission now
checks both extent and emitted-row coordinate compatibility in addition to
valid-history prefix compatibility. Unsupported combinations retain serial
q1 attention operations. The CPU actual-graph fixture explicitly enables
streaming WMMA and covers these padded exact geometries at both sides of raw,
compressed-padding and final-context boundaries for q1..5 and ratios1/2/4.
The ratio4 fixture uses the required double-width CSA pooling descriptors and
includes q5 intervals with two compressor emissions. After enabling combined
q4/q5 attention, the same test also checks combined-versus-serial topology at
those widths: 330 padded exact families, 660 explicit policy families and 40
CPU arena allocation oracles pass.
