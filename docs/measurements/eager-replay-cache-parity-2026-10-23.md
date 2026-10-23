Fixed-q3 replay locality and bounded two-entry follow-up
=====================================================

CPU-only source/record replay. No new model run, GPU work or build.

Actual paged target rounds call `deepseek4_paged_gathered_step` through
`DeepSeek4PagedTargetRound::Impl::run`, not the separate legacy contiguous
verifier cache. The paged FG key in `deepseek4_graph.cpp` includes each lane's
compressed-map extent and `compressed_emitted` flag. Official target metadata
has layers0/1 uncompressed, layers2..19 ratio2 and layers20..39 ratio1. At64K,
raw-history extent is fixed127 and mapped compressed history is padded in256-row
bands. For q3, steady topology therefore has TWO position-parity variants:
ratio2 emits alternate lane patterns `[0,1,0]` and `[1,0,1]`. Ratio1 emits every
lane. Map bands add occasional variants at256 target-token (ratio1) or512
(ratio2) boundaries, including mixed-band lanes near the edge.

Position, RoPE indices, scatter/state rows, compressed counts/maps and sample
identities are device input uploads. The per-round fill path does not rewrite
host op_params or tensor data pointers. Target scratch is retained by the
SeqEngine, so prefix snapshot/journal addresses in the FG key remain stable
through the request. Each graph slot retains its metadata, tensors and buffers.
No unavoidable always-mutating host scalar was found that would defeat the
full backend signature. Real arena retirement or registry rebinding may still
invalidate the backend executable and must remain authoritative.

The exact existing frozen current-kernel grid records are
`~/.cache/ds41-runs/decode17-current-kernel-settings-grid/{input,results}.json`.
Its prompt length is65672, restored prefix65536 and output budget512. The HEAD1
fixed-q3 case has245rounds: outputs1/2/3 occur82/60/103times. Advance position by
actual round outputs and width by `proposed+1` (the last round is q2). Simulate
key `(width,position%2,per-lane ratio1 padded visible,per-lane ratio2 padded
visible)`, with first use eager warm, second capture and later uses replay:

| Backend entry cap | Warmups | Captures | Replays |
| --- | ---: | ---: | ---: |
| 1 | 186 | 44 | 15 (6.1%) |
| 2, LRU | 9 | 6 | 230 (93.9%) |

Nine distinct keys occur including map-band edges and the final narrowed round.
This is a teacher-forced locality calculation on recorded outputs, not a new
quality/performance result or prediction that every eligible real graph fits.
It ignores other invalidations, metadata limits and opaque admission denial.
Normal active-publication outputs may differ. The one-entry normal run subsequently completed with **0 captures, 0 replays,
26 warmups and 89 signature-admission fallbacks** (6936 real GGML nodes). Thus
metadata admission, before locality, was the first actual blocker. The old
fully duplicated signatures requested4,879,424–4,941,824bytes while the16,773,120byte
metadata pool already held approximately11.9million bytes. No cache hit-rate
improvement has yet been established. HEAD2 reference divergence in that diagnostic grid is not used as
an output-equivalence claim here.

The follow-up implements exactly two backend entries, independently keyed,
warmed and captured, with LRU only for explicitly scoped verifier invocations.
Unscoped draft graphs do not participate in that LRU. Limits remain8192 nodes
per entry,16384 captured nodes globally, and8MiB TOTAL allocated signature
capacity across both entries. A victim's signature capacity is freed before
replacement allocation. There is ONE shared128MiB opaque permit subdividing the
existing1GiB provider allowance, not two separately charged bank reservations
and not a raised bank cap. HIP private allocation size remains unproven by that
conservative admission reservation. Capture failure retains the shared permit
while the other executable exists; the last executable's destruction releases
it. Range invalidation conservatively retires both entries before owner frees.

The maintained fixture now passes independent A/B graph alternation: each
variant warms/captures, then both actually replay with changing inputs and
bit-exact eager equality, without LRU churn. This qualifies component behavior,
not full-model throughput.

Exact real node counts are available without weight payloads through existing
`deepseek4_size_paged_verification`: metadata-only weights/cache, prepared rows,
HIP capabilities and actual adaptive/hash/Engram/capture/snapshot inputs produce
`DeepSeek4VerificationArenaEstimate::graph_nodes`. Startup already evaluates
these topologies and collects `max_nodes` for admission. Multiplying a two-layer
fixture by20 is not exact because fixed heads, captures and layer-specific
indexer/hash/Engram work differ. The live terminal `graph_nodes` statistic is
the next authoritative real-graph measurement; no extra build/load is needed.

Compact exact signature follow-up
--------------------------------

The signature now uses the existing graph visited hash table read-only to locate
an actual tensor's collision-resolved slot, verifies `used` AND pointer equality,
and keeps a separately admitted bitset of first visits. Missing dependencies or
oversized table geometry refuse replay. No hash or gradient table is mutated;
only8KiB of transient bitset is needed for a65536-slot table (hard maximum128KiB).
Every ordered node identity and all nonnull source identities/slot positions
remain serialized. Full tensor metadata is serialized once per unique tensor.
Pointers and integer dimensions/strides/flags use reversible unsigned varints;
all64bytes of op_params and names use reversible zero compression, including
bytes after a name's first NUL. There is no hash equality, truncation, floating
rounding or omitted source argument. TLS/environment dispatch policies remain
in the signature. Capacity limits and the original16MiB pinned pool are unchanged.

Parent-coordinated integrated GDB fixture passed in0.95s with34captures and
87actual replays across basic q1..q5 graphs, adaptive mixed-FFN roster/journal
oracles, TLS/op-constant invalidation and independent A/B alternation. Outputs
and journals match eager references bit for bit. Opaque/workspace teardown is clean.

The production-pressure regression uses two independently owned7000-node SCALE
graphs while withholding11,895,456metadata bytes. Active metadata after both
captures is12,894,064bytes against16,777,216byte capacity: approximately999KB
additional active metadata, including both compact signatures and control
owners. Four alternating changing-input replays occur without churn and match
the eager oracle exactly. No16MiB pool enlargement hides the observed obstruction.
The original normal failed allocations used the separately reported16,773,120byte
usable allowance; these component figures retain their own exact fixture values.

This directly establishes that the compact two-entry component fits realistic
metadata pressure. It does not prove actual full-verifier signature size,
normal cache hit rate, driver-private memory delta, target-output equality or TPS.
The next normal fixed-q3 64K run must confirm actual captures/replays and normal
quality/performance. There is no guarantee of17TPS and no such outcome is claimed.
