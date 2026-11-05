# Minimal adaptive four-stream prefill coordinator

2026-11-04, source-only design; no build/GPU/admission changes. Scope is
same-layer combined FFN for four independent causal128K prefixes, retaining
401408 capacity and four slots. All APIs below are PROPOSED, not implemented
in this commit. This is not a1600TPS performance claim.

## Existing multi-sequence pass: useful structure, incompatible execution

`DeepSeek4PrefillPass` (internal.h:1160; graph.cpp:10860–11116) already owns
row offsets, request caches and a bounded layer cursor. It builds attention
separately per sequence and one FFN over concatenated rows. Its backend and
engine call sites are `begin_staged_pass` (backend.cpp:1738) and
`advance_pending_images` (seq_engine.cpp:666). The latter explicitly diverts
adaptive requests to the separate current one-stager path.

Do not route adaptive DS4.1 through the existing pass unchanged. That pass:

- Computes ordinary HC pre/post without the maintained staggered carried pre.
- Does not apply Engram or maintain each sequence's n-gram reader context.
- Passes no tentative journal/capture completion into `build_moe_ffn`.
- Acquires no preferred-version snapshot/epoch lease or per-request manifest.
- Runs every layer over all input rows: no dependency cone or KV-only layer20.
- Captures no target feature tails, and cannot safely abandon partial caches.

It is a scheduling/container template, not an authenticated adaptive executor.
Reuse its class as an explicit new adaptive mode, preserving the old path.
Reuse the current stager's numerical primitives rather than cloning its math.

## One coordinator and one ownership domain

Refactor the current `AdaptivePrefillStager` private request state into a
member-state helper, then let one adaptive mode of `DeepSeek4PrefillPass` own
up to four members and ONE bank stager permit. Do not instantiate four stagers:
the bank intentionally admits one stager generation, and four independent
instances duplicate shared graph/reader ownership and cannot combine FFNs.

Each member owns request identity+slot generation, full prompt token owner,
prefix/checkpoint/current band position, its independent contiguous cache,
Engram token context, target feature window/progress, layer journal+epochs+
ranges/status, and residual/carried-HC state. Request/hash/token IDs never use
combined-row positions. Its canonical final slot remains in the existing paged
pool; import only a successfully committed prefix/checkpoint into that slot.
Caches cannot alias across members. Slot reuse requires matching generation.

Shared once: model graph-workspace scope, HC mirrors/hash tables, one layer
preferred-version lease, one foreground execution owner/one bank generation,
one reusable attention/Engram arena, one physical Engram key/read-scratch buffer
and at most one reader thread, common FFN graph/arena, and bounded packed FFN
inputs/output. Serial per-member Engram prepare/apply can reuse that buffer
after the actual GPU fence; each read still receives its own immutable token
context and updates only that context. Do not concatenate token histories.

## Bounded same-layer execution

At band begin, choose up to512 rows/member for an initial total<=2048; use the
existing chunk planner independently for endpoints/tails. Validate and reserve
ALL member and shared owners before GPU writes. Initialize HC through the
existing device-repeat primitive. A cohort descriptor records per member:
request/generation, cache owner, original absolute band start/length, packed
row interval, feature owner, and journal owner. It contains no arbitrary raw
pointers without their owners.

For each model layer:

1. Call the existing dependency-cone/suffix/KV-only planners per member using
   that member's endpoint and original64-row coordinates. A zero-row member
   does no attention/FFN. A KV-only member uses the existing KV producer and
   contributes no FFN rows. Do not renumber surviving rows to packed positions
   for RoPE, masks, cache/selection writes, Engram or journal positions.
2. Prepare model admission once at the safe boundary, then acquire one actual
   layer preferred-version snapshot shared by all row segments. Set each
   member's existing request/base/epoch header and layer range separately.
3. For each nonempty member, run the maintained Engram, staggered HC and
   attention through the FFN-input boundary. Copy that member's FFN input into
   independent packed storage before reusing shared attention scratch. Keep
   its canonical residual, HC join coefficients and carried pre independently
   alive. This preserves independent attention and shares no unrelated KV.
4. Initially preserve per-member normalization, routing and shared-FFN branch
   shapes, then run ONE existing bulk routed FFN over packed active rows. Hash
   routes use concatenated actual token IDs in the exact same segment order;
   learned routing keeps the same six routes/weights. This shares routed expert
   work. Shared-FFN and attention dense projections remain per-member initially;
   further shape changes need separate numerical qualification.
5. Scatter output views into each member's existing staggered HC-post join.
   Capture each requested target feature interval from the resulting member
   residual exactly as the current stager does. Fence before publishing/yield.

Initial supported text geometry must preserve every existing per-segment
minimum: do not turn a<=5-row segment into an unsupported bulk-capture call
just because total rows>5. Reject/cohort-fallback at descriptor formation or
use an already qualified per-member tail path. Mixed widths, empty late-cone
segments and KV-only segments must be explicit, not hidden padded queries.

## Small API changes with clear numerical boundaries

1. Extract current `AdaptivePrefillStager` member lifecycle helpers:
   begin/reserve band, prepare layer through FFN, finish layer from supplied
   FFN output, commit/import band, cancel/retire. The existing single-stream
   `step()` composes these same helpers, retaining its tests and behavior.
   The typed FFN boundary owns residual/pre/split/input storage and records
   original absolute row ranges; it cannot survive owner retirement.
2. Add separate adaptive begin/layer mode to `DeepSeek4PrefillPass`, accepting
   those member descriptors and an admitted aggregate-row ceiling. Keep the
   existing nonadaptive `begin/run_layers` behavior. No global five-token or
   cohort12-row limits change; this is the existing bulk-prefill family.
3. Extend the private FFN graph producer (`ds4_define_prefill_ffn` and
   `build_moe_ffn`, graph.cpp:775/5670) to accept typed capture segments rather
   than only one journal. Routing IDs/weights are already available inside
   these builders. After one FFN, attach one existing
   `ggml_ds41_prefill_capture` node per segment with contiguous segment views
   of FFN result, normalized inputs, IDs and weights and that segment's
   journal. Retain all capture completion roots. This needs no new bulk FFN
   kernel and preserves existing per-request sampling cadence/identity.
4. Keep per-member `commit_prefill_chunk` with the existing GPU provenance
   validator. After all layer work succeeds, merge each member's own complete
   journal/ranges. This API does not republish expert tables between commits;
   no new multi-request journal format is necessary. Do not claim atomicity
   across unrelated requests: if a later merge fails, earlier committed
   members remain committed, failing member is not imported. Prevalidate all
   manifests before merging if the integration requires all-or-none policy.
5. Engine `advance_adaptive_bulk` selects all eligible pending requests at a
   band boundary instead of one request until completion, and feeds this one
   pass. Retain existing checkpoint/import/final-token handling. Cancelled
   members remain physically leased until in-flight work fences, then skip
   their journal merge/import and free their private cache. A kernel failure
   fails all affected uncommitted member bands; no partial cache is published.

## Physical plan: no four-stager or logical-byte credits

Four private contiguous histories are real additional owners. Their existing
max-context allocation cannot be assumed covered by the canonical four-slot
paged cache, or by the old ONE-stager proof. Initial conservative plan charges
four producer-derived cache+selection layouts; future endpoint-sized temporary
histories are a separate explicit capacity choice/proof, not a silent reduction
of configured401408 capacity. Copying whole prefixes into one recycled cache
at every band would produce quadratic copy traffic and is not the proposal.

Use `deepseek4_size_prefill_owners` cache/selection/token/feature/layout helpers
per member; charge shared model mirrors/hash owners once. Add common FFN graph
and capture-view copies using the actual new builder and complete kernel-query
union. At4×512, residual storage alone is160MiB (20480 F32×2048), before packed
FFN inputs/outputs (40MiB each), transport, epochs/journals and feature windows.
Do not inherit the old pass's two combined HC buffers plus four duplicate
member buffers: choose and prove the actual producer layout.

A shared attention/FFN arena can be charged as max only if prepare copies all
surviving outputs into independently owned packed/residual storage and fences
before replanning. Otherwise charge the sum. Per-member selection storage,
feature tails, async Engram children/stacks and owner metadata remain physical.
Serial one-reader design reduces duplicate key buffers but does not eliminate
any member's token/history context. Keep full baseline, host guard and phase
handoff proof. No complete new admission exists yet.

## Minimum review/tests before selecting the mode

- Existing single-stream stager remains byte-exact after phase extraction.
- Tiny actual4×bands vs four serial references: nonzero distinct cache/history,
  permuted slots, two consecutive bands, learned+hash layers, Engram enabled,
  ratio1/2/shared selections, carried HC, exact journal identities/epochs/counts,
  feature intervals and final logits under qualified numerical expectations.
- Causal endpoint mixtures: normal, KV-only20, late empty/cropped segments and
  checkpoints; compare full retained canonical state to existing producer.
- Cancel one member between layers/after FFN and reuse its slot only after
  physical retirement; three surviving outputs/journals unchanged.
- Actual metadata producer proves4×512 plus mixed active-segment shapes, all
  capture copies, kernel request union and owner high-water without enabling
  the engine. No40-layer/full-prefix duplication hidden by a shared label.
- Short real4×16K baseline vs coordinator, then four fresh128K qualification
  with the shared first-request→last-first-token metric. Kernel reuse alone
  cannot establish1600TPS.


## Implementation order and performance gate

Proposed ownership split, with no engine activation in the first stages:

1. FFN agent: standalone actual packed FFN producer and per-segment capture
   roots, no scheduler/cache/backend changes. Preserve per-member norm/router/
   shared branches. Tiny fixture checks outputs and complete independent
   journals against serial calls; expose the same producer for metadata.
2. Graph agent: concrete four-history/cache-view physical layout and ownership
   bounds; identify whether native paged history can be consumed without a
   duplicate full-capacity contiguous cache. No assumed logical-byte credit.
3. Stager owner: extract the existing layer-to-FFN and FFN-to-layer boundaries,
   preserving single-stream output/owners, then add a single multi-member
   coordinator using those helpers. Keep ordinary serving selection unchanged.
4. Compose actual cache+graph+capture+Engram owner/kernel proof, then small
   engine cohort/cancel/slot-generation fixtures. Enable only an authenticated
   admitted row/history envelope with correct fallback outside it.
5. Compare actual four-stream16K control, then fresh128K shared-wall benchmark.

The parent reports approximately3.2x in its bounded packed-FFN experiment.
That is motivation for stage1, not a whole-prefill forecast. Applying3.2x only
to the older measured39.14% FFN wall share yields an optimistic whole-step
speedup of1/(0.6086+0.3914/3.2)=1.37x, before packing, protocol and ownership
costs. Current band sizes/rosters differ, so even that is a sensitivity example,
not a current prediction. The remaining dense/attention/host work must be
measured on the new control before attributing progress toward1600TPS.

### Exact ready-count admission

The coordinator accepts an explicit request span of one to four members. The
engine uses the existing bounded scheduler coalescing window, then submits the
actual ready count. It does not wait for four requests. All submitted members
must still satisfy the same equal-prefix, fresh bounded-history, checkpoint,
identity, and typed admission predicates. An unequal set retains the ordinary
serial fallback. Requests above the bounded history retain the ordinary
401408-context path and its existing 512-row admission. Fixed-capacity member
arrays remain four-wide, but only admitted members allocate caches, boundaries,
or feature owners. Cancellation treats unused capacity as absent; publication
and failure propagation iterate the evaluated member count.

The existing complete packed allocation family already includes one through
four surviving members and uniform effective rows6..2048. This change does not
reduce its physical floor or publish new memory credits. CPU tests cover the
admission predicates; runtime numerical qualification of initial singleton and
partial cohorts remains a separate GPU check.

### Metadata lifetime candidate (not implemented)

The present owner envelope multiplies the complete per-member metadata bound by
four. At 2048 rows the attention context alone reserves112MiB and a262144-node
graph. Each member's attention metadata is retired and fenced before preparing
the next member. A future producer may separate persistent cache, selection,
transport and member-control metadata from these temporary phase contexts.
Only the temporary attention/HC/Engram contexts proven retired at each boundary
may use a phase maximum. The packed32MiB context remains live while its external
boundary views are used during member preparation and finishing, so it cannot
simply be folded into that same maximum. Generation-owned HC span controls and
all persistent per-member owners remain charged. The minimum candidate saving
is three duplicate attention-context reservations (336MiB), conditional on an
exact producer/runtime lifetime split; no such saving is enabled here. Reducing
node capacities additionally requires complete actual-builder bounds, not the
observed109-node packed graph alone.

The attention-context lifetime has two distinct ends: the attention block's
`ContextRetirement` frees its GGML headers, but `ReusableGraphMetadata` can
retain the112MiB mapping. It is the subsequent stager call to
`deepseek4_retire_adaptive_prefill_layer_graphs` (after each prepare or KV-only
step, and after each finish) that calls `deepseek4_release_retry_scratch`,
`prepare_for_new_prefill`, and `release_serial_prefill_arena`; the last resets
`serial_prefill_metadata`. The shared generation's gallocr owners retain device
arenas, not this context mapping. Therefore a future accounting change must
key the phase maximum to this explicit retirement boundary, not merely to
`quality_ggml_free`. `PinnedGraphMetadata` retires the reservation only after
its mapping is physically unmapped. This source trace does not yet establish a
complete reduced metadata envelope for HC, Engram, cache, and packed contexts.

The tiny numerical fixture accepts `DS41_COHORT_MEMBERS=1..4` (default4). Its
initial member count is independent of later cancellation. Planned short
qualification uses existing mixed, causal, and Engram modes with counts1,2,3;
all modes compare complete retained cache states and final feature captures,
actual per-request first-layer journals at every band, and committed route and
native counts against isolated serial executions. It also checks that absent
members allocate no stager, cancellation excludes publication, and ordinary
full-history mode cannot start until the generation and asynchronous children
retire. These cases are source-prepared, not GPU-qualified by this change.

A narrow producer correction now exposes
`DeepSeek4PrefillOwnerEnvelope::member_serial_attention_metadata`, populated
from the actual attention-context reservation maximum in the unchanged sizing
builder. The cohort composition subtracts exactly `(members-1)` copies of this
field from the old additive member total using checked arithmetic. All other
member metadata, the packed context, boundary metadata, and shared HC charges
remain unchanged. Ordinary full-context envelope composition is unchanged.
At2048 rows the removed duplicate reservation is336MiB; at1024 it is240MiB;
at512 it is192MiB. This arithmetic is CPU-tested for counts1..4, including
invalid splits and overflow. Actual descriptor producer receipts and numerical
fixtures must be rebuilt before using the reduced startup floor.

`ReusableGraphMetadata::reset` additionally calls `require_idle`, which throws
if any context still retains the mapping, synchronizes the backend, invalidates
capture keys, and releases its metadata owner. `PinnedGraphMetadata` then
unmaps the storage before retiring its physical reservation. The explicit
retirement therefore either ends the member's attention mapping before the
next member or fails; it does not silently credit a retained context.

### Proposed packed attention boundary (source audit only)

The current `build_mla_qkv_projection` already separates Q-A, normalized Q-LoRA,
Q-B, and normalized KV from `build_mla_attention_lane_core`. The lane core
accepts a prepared projection and can return an unprojected context;
`build_mla_output_projection` is separate. A prefill-specific range slicer must
accept `(first,count)` because the existing `ds4_slice_projected_lane` is
one-column-only. Four contiguous private lane bindings must retain their own
raw/compressed KV, compressor counters, selection store, source identity, and
position. Packing projections does not require packing or block-diagonalizing
attention scores.

The first candidate should be one actual GGML DAG: packed normalized member
inputs -> packed projections -> four independent attention cores -> packed
output projections -> per-member views. Define explicit rotation states rather
than inferring them from pointer presence: current prepared projections imply
KV is already rotated; production flash prefill may leave Q unrotated for
kernel-fused RoPE; the context return hook suppresses standalone inverse RoPE,
while some kernels already fuse that inverse. The descriptor must distinguish
unrotated Q/fused-Q-RoPE, rotated KV, and pre-/post-inverse-RoPE contexts. Preserve
the selected production rounding boundary before any output quantization.

Runtime hooks would split the existing composite prepare into
`stage_attention_inputs` (layer0/Engram/HCpre-attention), combined graph
evaluation, and `stage_ffn_inputs` (HCpost-attention/HCpre-FFN). The latter
produces the existing retained FFN boundary. Existing packed FFN and finish APIs
then remain usable. Counters advance once per actual member core; all member
boundaries finish before canonical publication or next-layer work.

At four2048-row members, F32 Q and context each occupy1GiB; Q-LoRA40MiB,
KV16MiB, normalized member inputs160MiB, and output-A's low-rank result256MiB.
The current serial attention keeps only one256MiB Q/context member live.
A shared gallocr can own the combined graph, but current per-member phase
retirement cannot occur while later graph nodes borrow its projections. The
existing serial-phase maximum is not an admission proof for this graph.

Q/context aliasing is not currently justified. The allocator tracks shared
base-tensor liveness, so the packed Q base remains live until the last member
core, even if earlier member slices have no readers. Flash attention is not a
generic in-place GGML operation. Explicit aliasing would need proof that every
Q reader, including separate QK/PV passes, fused RoPE, and any indexer branch,
finishes before the corresponding context stores. Multiple blocks or passes
can share query rows; same shape alone proves nothing. Safe first admission
must allow both Q and context live, measured with the actual builder.

A lower-memory variant retains packed Q but immediately runs output-A for each
member context, retaining only the256MiB packed low-rank result for one shared
output-B projection. This bounds live contexts to one256MiB member plus the
low-rank plane, at the cost of foregoing shared output-A. It still needs actual
last-use allocation proof; core graph order alone does not imply suballocation
aliasing. Another independent option is a logical wide FFN band assembled from
smaller chronological attention tiles: retain collapsed FFN inputs/splits and
carried coefficients across tiles, then run one wide packed FFN and tiled
HCpost. Selection offsets remain band-local and cache/counter writes remain
chronological. This decouples FFN width from attention scratch, but requires a
logical-band transaction API; calling the current prepare multiple times and
committing each tile changes the intended layer ordering.

The measured36.65s dense category is an upper bound on attention projection
savings, not a forecast: it includes other roles and existing2048-column GEMMs
may already be compute-limited. Choose between combined attention and tiled
logical bands only after metadata peaks and existing role timings establish
that the additional retained planes fit and address a substantial bottleneck.
No implementation or admission change is included in this proposal.
