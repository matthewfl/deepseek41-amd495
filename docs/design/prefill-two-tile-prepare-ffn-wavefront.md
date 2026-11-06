# Two chronological tiles: prepare/FFN overlap feasibility

Source-only audit of the completed untraced `four128k-lightweight-wall-v1`:
524288 fresh tokens, 914.457s / 573.333TPS; prepare494.064s, packed FFN386.477s,
finish23.924s. No implementation, build, GPU test or production admission proof.
This keeps two existing packed8192 FFNs, rather than one16384 FFN. The earlier
[macroband design](prefill-ffn-macrobands-attention-tiles.md) does not test this
cross-layer overlap. Existing [attention/Q-B overlap](../evidence/attention-dense-overlap/README.md)
tested a different pair and older four-pass attention; it is a caution about
contention, not a result for concurrent current prepare/packed FFN.

## Dataflow: possible, but not by calling the current stager twice

For a4096-row/member macroband, let A/B be consecutive2048-row slices. Inputs of
both tiles at layerL are their completed layerL-1 canonical HC residuals.
PrepareB(L) needs A(L)'s KV/compressor writes, but not A(L)'s FFN output. After
finishA(L), prepareA(L+1) needs no B(L+1) future keys. Thus this wavefront is
mathematically causal:

```
prepare A0
FFN A0       || prepare B0
finish A0
FFN B0       || prepare A1  [A1 waits finish A0 and prepare B0]
finish B0
FFN A1       || prepare B1  [B1 waits finish B0 and prepare A1]
...
```

There remains ONE chronological prepare lane and ONE packed-FFN lane. Raw,
compressed and selection mutations belong only to prepare. FFN consumes retained
collapsed input, its own routing/journal/version owners and immutable weights;
it does not subsequently read attention KV. HC finish writes only the matching
canonical tile and must consume FFN output before that FFN arena is reused.

Relevant current source (root source-equivalent to the measured snapshot):

- `adaptive_prefill_stager.cpp:940–975,977–1028`: one complete prepare/member,
  one packed graph, all joins, then advance. It has one outstanding boundary.
- `adaptive_prefill_stager.cpp:246–324`: one current residual/CPU coefficient,
  journal/epoch/range transport and Engram read owner per chunk.
- `deepseek4_graph.cpp:15885–15899`: prepare advances compression counters and
  the single cache.cur_pos; `:15940–15959` finish requires that exact cur_pos and
  current band/journal/coefficients/selection/version bindings. Preparing B and
  then finishing A through this API MUST reject. Do not override cur_pos or
  temporarily impersonate another band: introduce typed per-layer/tile frontier
  and outstanding-boundary authority.
- `deepseek4_graph.cpp:12329–12457`: phase main gallocr is explicitly shared
  between prepare and FFN, with active_cache/packed exclusion. That maximum is
  NOT permission for concurrent live allocations. Retirement currently fences
  and requires quiescence (`:15983–16027`); it cannot trim a live sibling phase.

## Raw history, shared sources and exact precision

**No4096-row raw-cache enlargement is inherently required.** Each layer owns
its own raw ring (`deepseek4_graph.cpp:2700–2708,16478–16494`). The chronological
prepare snapshots at most128 prior F16 rows before ring writes, then attends
using its2048 current rows (`:2872–2903,2924–2940`). Its backing is at most2176
rows, while a query sees at most128 raw rows. B(L) cannot overwrite the distinct
raw ring for L+1; B(L+1) starts only after A(L+1) attention consumed its snapshot.
Do not confuse this backing with a need to retain a complete4096 or20480 history.

Shared compressed sources2/8/14/20 and index sources2/8/14/20/24/28/32/36 make
**transport lifetime**, not merely global cursor bookkeeping, essential:

- Compressed KV/index keys are append-only in the bounded fresh-prefix cache;
  A's old rows remain after B appends. Per-query causal counts must still clip
  the later physical frontier (`:2057,2713–2718,3033+`). Ratio2 source state must
  update A before B; ratio1 has no recurrent pooling state. The existing writer
  guard is `lane.write_comp` (`:2948–3025`). Never let an A reader treat B's host
  count as its causal visibility.
- Current selection carrier is a mutable I32 `[top_k(+candidate rows),columns]`
  store, with allocation generation but no per-source/tile validity
  (`:4332–4403`). A/B require disjoint column slices plus typed source/frontier
  authority. B at a source must not overwrite A selections still needed by
  higher layers; A reaching a newer source must not invalidate B's older source
  slice. Keep query/Q-LoRA inputs and any referenced carrier alive until their
  last actual consumer. Views into a reused2048-column slot are not two owners.
- Norm, QAT, Q/K/V packing, selected IDs, sinks and all BF16/F16/F32 edges remain
  unchanged. Chronology is rescheduled, not attention membership or precision.
- Engram apply is tokenwise in `deepseek4_engram_apply.cpp:100–128`; it adds no
  hidden activation recurrence between A/B. N-gram table keys DO depend on the
  correct immutable prior prompt-token context. Existing stager resets
  engram_before_ per layer and starts the next asynchronous layer read after
  finishing the current one (`adaptive_prefill_stager.cpp:389–477,640–658`).
  That schedule cannot overwrite B's keys with A's next Engram-layer read.
  Either schedule one physical key buffer per member by explicit (tile,layer)
  completion events, or charge two key buffers; keep every IO child/scratch/
  source lease until completion and cancellation retirement.

## Required live owners; no free-headroom assumption

Two canonical HC tile banks total1,342,177,280B at four4096-row members versus
671,088,640B for the current four2048-row members: +640MiB. Two retained collapsed
FFN-input banks total335,544,320B versus167,772,160B: +160MiB; split and CPU carried
coefficients also double (additional786432B and131072B respectively). These are
payload arithmetic, not aligned producer receipts. Two journal/range/epoch
banks, tile control and source-selection slots are independently required.

Only ONE packed8192 FFN arena is needed because FFN A/B remain serialized.
But ONE prepare arena must coexist with it; replace the current phase MAX with
an actual simultaneous live union, including both backend pool requests and
capture/metadata. Prepare's attention HCpost and FFN-finish HCpost may execute
concurrently and cannot silently borrow one mutable allocator. Separately size
that join owner or deliberately serialize it and include the lost overlap.
Q/context remains one current2048-member prepare, not a packed8192 Q plane.
Engram keys may need an extra192MiB across four members if double-buffered;
serialized event-owned reuse avoids that payload at possible IO latency cost.

The current `MandatoryWorkspaceCudaProvider::acquire_eager_replay_opaque`
(`mandatory_workspace_cuda_provider.h:251`) has one device-provider replay
permit, guarded by `replay_opaque_live_`. Two independent captured replay
contexts cannot silently share that reservation. The first overlap discriminator
therefore disables generic and owned replay and measures ordinary asynchronous
dispatch with independent context pools. It establishes neither captured-server
scheduling nor multi-replay admission. If concurrency wins, production capture
needs explicitly priced multiple permits and corresponding fence/teardown proof,
or one authenticated executor that owns the complete concurrent DAG. Disabling
capture in the server is not the proposed production solution.

Keep ONE bank generation and charge both child phase owners. Current13GiB cap
is not free capacity;401408 context/four slots/8GiB guard and ordinary fallback
remain unchanged. Actual gallocr+pool union, retained owners and full physical
readmission must prove fit before serving integration.

Both tiles must keep distinct captures/journals; never reset A's counters while
FFN A runs. Hold actual immutable active-format/pointer payload leases for every
in-flight layer, and keep registry ownership/publication rules. No expert
precision-per-sequence records are needed. Commit adaptive observations and
publish scheduler/checkpoint/feature completion only at a validated quiescent
transaction boundary; cancellation fences both streams and abandons private
partially mutated KV rather than exposing a half-macroband.

## Finite pipeline budget, not a TPS prediction

Holding all other costs fixed, the unlimited two-stage overlap illustration is
`max(494.064,386.477)+33.916=527.980s`, or993.016TPS. It narrowly misses1000 and
excludes contention, startup/drain and new ownership/launch work. It is not a
universal hardware ceiling: other algorithms or overlapping finish change the
premise.

If both tile joins are required before every layer advance, only FFN A hides
under prepare B. Uniform/balanced illustrative costs give
`914.457−386.477/2=721.219s` (~727TPS); that is NOT a rigorous bound for irregular
real layer costs. Cross-layer wavefront removes this per-layer drain, but still
starts/drains every4096 macroband and must handle actual cone-pruned jobs.
The observed2560 prepare steps versus1305 FFN graphs forbid assuming forty
identical FFN stages. KV-only/zero-work slices and final suffixes must retain
absolute-row plans and must not acquire gratuitous FFN work.

For actual per-job durations, compute the finite ideal with two lanes and
per-tile dependencies. With P_end / F_end denoting completion (F includes its
required HC join), each layer satisfies:

```
P_A_start = max(P_B_previous_end, F_A_previous_end)
P_B_start = max(P_A_end,          F_B_previous_end)
F_A_start = max(F_B_previous_end,P_A_end)
F_B_start = max(F_A_end,         P_B_end)
```

Set genuinely absent jobs to zero and preserve their required KV events. Real
per-layer/tile untraced durations are needed to evaluate this, rather than
spreading494/386 seconds uniformly or substituting old profiler kernel sums.

## Smallest useful model-free discriminator

Before any engine wavefront implementation, combine two EXISTING numerical
producers with independent admitted owners/streams in one process:

1. Current production MLA prepare block at memberT2048/H64/D512: actual MXFP8
   Q_A/Q_B/KV and outputA/B, F32 HC contracts, current fused64 attention and causal
   selection/cache semantics. Four member graphs execute chronologically on
   the prepare stream. Start with ratio2 non-source layer9; a source8 case must
   add its real index-query/scorer/topk and source-cache update before claiming
   representative source coverage. No Engram shortcut can qualify its layers.
2. Existing current-library packed8192 mixed48native/336compact FFN fixture,
   unchanged GU/down/shared/routing/capture and original payload precision.
   Keep real distribution/control labels; small six-expert maintained stager
   is a correctness fixture, not representative performance evidence.
3. Require full standalone/serial/concurrent output comparisons, finite checks
   and existing FP64 spots before timing. Use a common start event and joins,
   same equal work, rotating ABBA, unprofiled hostwall+HIP events. Separate tiny
   trace proves overlap; do NOT include SDK profiling overhead in timing after
   the measured1.15x profiling distortion. Record resources and actual live
   allocation union. No standalone kernel-time subtraction as exact savings.

This is a new concurrency pair, not another tile or wider-FFN sweep. If the
combined block does not substantially beat serial equal work, do not implement
wavefront serving merely because the aggregate max illustration approaches1000.
If it wins, the next gate is an actual two-tile/two-layer state+journal/reference
fixture, followed by complete phase-owner sizing; no full model load is needed
for those gates. No current result proves the overlap or admission.

## First necessary concurrency control completed

The [complete packed FFN plus four current fused64 attention control](../evidence/ffn-current-fused64-overlap/README.md) now passes full serial/concurrent output, journal, input-immutability, attention FP64 and allocation-refund checks. Two windows per arm give 402.215 ms serial versus 377.782 ms concurrent (1.0647x). This is a modest packet-level observation, not the near-perfect overlap assumed in the 993 TPS illustration. Independent streams alone do not prove concurrent wave execution; kernel-interval attribution is pending a separately scoped trace.

This pair omits dense projections, indexer, HC, Engram and chronological state updates, and its controlled native-route fraction differs from the serving run. It therefore does not qualify the full-PREP wavefront or prove its impossibility. No serving scheduler rewrite is justified by this result alone. The next step is a bounded trace of the same diagnostic binary to distinguish limited temporal overlap from interference during overlapping intervals, preserving untraced timing as the performance evidence.

## Measured-contention follow-up: attention delayed until down

New exact-binary trace: `~/.cache/ds41-runs/ffn-current-fused64-overlap/trace/analysis.json`
(source analyzer in `bench/analyze_ffn_fused64_overlap.py`).
Four-attention control's serial FFN kernel union329.781ms includes compact
GU136.870ms, native GU33.255ms, compact down75.824ms and native down18.880ms.
Concurrent attention intersects72.625ms of compact GU but **zero** compact or
native down. Therefore unchanged down durations are NOT overlap evidence.
The instrumented four-attention sum grows87.113→173.101ms; shared GEMMs
25.937→52.335ms and compact GU136.870→168.650ms. Use unprofiled ABBA for speed;
these trace intervals only locate interference.

Current SDK resource fields (LDS/VGPR/workgroup threads; not an achieved occupancy
measurement): compact GU55296/256/256, compact down36864/224/256, native
GU36864/224/256, native down27648/176/256, fused64 attention57856/192/512;
all scratch0. The Q2 code-object/API resource census historically reports a
smaller169logical VGPR count; do not silently substitute it for this trace's
reported allocation or infer physical residency from either alone. Under a
uniform-WGP-placement model, two compact down CTAs+attention exceed128KiB LDS
by512B and1536VGPR/lane slots by128, whereas two native down CTAs+attention fit
those necessary sums. Neither calculation proves scheduler placement/residency.

For the control's39727 valid compact routes, useful GU=1.874555TF versus
 down=.937278TF, approximately13.70 versus12.36TF/s in serial profiled intervals.
They use the same matrix arithmetic units. Full BIG128-route-panel source
payload per valid route, excluding padding, auxiliary lookups/metadata/caches:

|Payload bytes/route|IQ2 GU|Q2 down|
|---|---:|---:|
|Encoded weights|47520|30240|
|Retiled BF16 activation reads|184320|184320|
|Output|4608 (BF16 hidden)|20480 (F32 routed)|
|Sum|236448|235040|

The weight model uses2×66B/256 GU versus84B/256 down, D5120/H2304. GU18 output
M tiles and down40 produce the SAME activation-request payload. SMALL/tails
change these values; this is not an exact actual-roster traffic count or DDR
measurement. Down's smaller encoded input is largely canceled by its larger
F32 output, so a Q2 label is not evidence of complementary bandwidth/compute.

A before-down event after native hidden (`mmb-ds41-bulk.cuh:222–225`) can test a
new pairing without changing any kernel math: attention stream waits for it,
FFN continues down/combine, final common join measures equal whole work. Include
the event in every arm, preserve all outputs/journals, and use a separate trace
to prove actual down intersections. Serial down94.704ms versus attention87.113ms
allows an optimistic zero-interference packet saving of at most87.113ms
(417→330ms,1.264×), not a measured benefit. Native-only down is just18.880ms.
Old traced full-run attention118.981s is itself an absolute additive ceiling on
hiding that attention work; it cannot be transferred as an untraced stage
measurement. Current untraced down duration is unknown. This is ONE placement
discriminator, not a demonstrated different bottleneck or a1000TPS strategy.

## Delayed-start control completed: no integration

The [private before-down control](../evidence/ffn-before-down-overlap/README.md) is negative. Same-binary whole-packet serial/immediate/delayed execution preserved all numerical and ownership gates. Four attention members measured 374.153 ms serial versus 400.003 ms delayed, a 6.91% latency regression. Both delayed windows were slower than both serial windows. Complete MMB device text and resource notes matched the baseline byte-for-byte; only a precreated host event controlled placement.

This does not support building the wavefront around a purportedly complementary down phase. Immediate overlap was noisy in this new run, so the earlier 1.0647x packet observation is not a robust cross-run gain. Different run state and backend snapshots preclude interpreting changed serial times as a kernel improvement. No further phase sweep or serving implementation follows these controls. Full preparation includes additional work not tested here; its universal optimality is not established. The private event hook remains outside the serving branch; its source checkpoint is `7503743d` in the diagnostic worktree.
