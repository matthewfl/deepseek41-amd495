# Execution workspace sizing

The execution bank should reserve enough memory to run every admitted request shape, while using surplus memory for reproducible graph caches. A smaller cache allowance can keep the complete expert baseline and MTP weights resident, avoiding expert reads during inference. The 12 GiB experiment demonstrates this tradeoff for one configuration; it does not establish a general working minimum.

## Production admission

The normal authenticated, two-slot HIP/MTP startup now consumes the combined
header-only execution estimate before loading weights. Its internal prefill
ceiling is 3,072 rows. The estimate includes the prefill owner envelope, shared
HC mirrors once, the active verifier and replacement overlap, retained MTP
graphs, Engram hash storage, one serialized kernel-pool bound and the unchanged
1 GiB reserved platform allowance. Canonical paged KV, checkpoints, MTP request
state and immutable weights remain their separate existing startup buckets.
An inside-bank quality workspace adds its exact private quota to the working
floor; it cannot consume the ordinary inference floor.

Admission requests the derived floor during startup instead of committing all
remaining memory to optional execution caching. The first implementation granted
that surplus before physical MTP materialization; its actual startup subsequently
evicted baseline experts and the smoke test spent most of its time on demand I/O.
The preferred capacity remains metadata, not a second memory promise. Ordinary
graph caching still uses unused space inside the admitted bank. Admission
preserves the complete compact expert baseline whenever it fits with the floor.
Under tighter memory it preserves the minimum runnable expert working
set and existing demand-loading behavior. The 8 GiB host margin is unchanged.
Unsupported profiles retain their original allowance; an attempted normal
profile with incomplete sizing fails before loading weights.

The derived kernel ceiling is installed only after binding its owning workspace
provider. Cached pool blocks can be physically retired after a stream fence;
active operands cannot. Normal paged MTP uses the same backend as its target.
Graph-only peer retirement before resumed prefill preserves canonical KV and HC
mirrors while removing reproducible decoder owners that could obstruct a new
prefill allocation. The original 4,096-row composition passed 14 coherent-build
checks but failed actual residency after MTP startup. The smaller qualified
family and floor-only policy require their own integrated checks and normal-launch
64K benchmark. The reserved platform residual
is a qualification assumption, not a measured zero or spare cache allowance.

## Next implementation slice

Separate topology construction from allocation at two existing production boundaries:

- `ds4_build_fused_verify_graph` in `deepseek4_fused_verify.inc`, immediately before graph allocation.
- The layer-major attention, HC, and FFN graph slices in `deepseek4_step_layer_range` in `deepseek4_graph.cpp`.

Both production execution and startup sizing must call the same topology builders. A build context supplies typed weight/cache descriptors, HC geometry, request shape, and output/capture requirements. The result contains the graph and named inputs. Production then allocates, uploads, and executes it; sizing stops before those operations. Keep the first slice limited to the normal single-device paged engine and reject unsupported sizing profiles explicitly.

`ggml_gallocr_reserve_n_size()` already simulates allocation without allocating backend payload. Production uses it for fused verification and prefill graph growth. It reports graph arena requirements, including allocator alignment and chunk layout; it is not a complete execution-memory estimate.

Current builders are not metadata-only: they initialize HC mirrors with tensor reads, allocate pinned metadata, and bind live cache/mirror storage. Those side effects must move outside the shared topology boundary. Do not add a separate approximation of the graph's mathematical operations.

## External storage and allocator behavior

The current gallocr considers a tensor with non-null `data` or an existing `buffer` externally allocated (`ggml-alloc.c`, `ggml_gallocr_is_allocated`). Plain `no_alloc` weight tensors have null data and can therefore be counted as temporary allocations, incorrectly charging the entire checkpoint again.

Sizing needs explicit external-leaf semantics for immutable weights and persistent cache storage. Use a narrowly scoped allocator predicate or a non-executing metadata buffer abstraction with correct view relationships. Do not manufacture apparently valid payload pointers. The sizing path must never upload, dereference, read back, or execute these descriptors. Preserve tensor types, strides, views, and backend allocation-size rules.

## Bound simultaneously live owners

The working bound is the maximum of phase totals, not the sum of every graph shape retained in the cache. Each phase must include its persistent owners and any allocations that overlap a transition.

| Phase | Owners that must coexist |
| --- | --- |
| Cold or continued prefill | Contiguous staging cache, chunk embeddings and HC residuals, Engram reader scratch, publication/journal metadata, capture buffers, and the largest live layer graph set |
| Target verification or q1 decode | Canonical paged cache, feature windows, bounded rollback arena, request sampling/logit scratch, and the whole-model verification graph |
| Draft proposal | Immutable draft weights, projected context windows, admitted host scratch, draft graph and temporary outputs; include target owners retained across this phase |
| Phase transition | Both old and new owners until their actual fences, destruction, and allocator retirement complete |

Paged KV, prefix checkpoint state, immutable draft weights, and transport storage already have separate geometry accounting. Keep those buckets separate and count each once. Per-slot owners scale with slots; serialized shared round owners do not.

Backend operations also allocate scratch outside gallocr. For example, `ggml-cuda/mmq.cu` uses pool allocations for quantized activations, routing IDs, and expert bounds. Retain or derive a checked platform/pool allowance and account host metadata and physical page rounding. A graph-arena estimate alone must not become the bank capacity.

Enumerate the admitted topology classes: source and shared-reader layers, output/capture layers, supported verification widths and active lanes, prefill chunk sizes, and compressor/history-bucket boundaries. Maximum context alone is not proof that every temporary reaches its maximum there. Any reduction of the enumeration needs an explicit monotonicity argument.

## Choose the final bank before baseline admission

Compute fixed persistent buckets and a checked execution working bound first. Reserve the unchanged 8 GiB host margin, immutable model/draft storage, and other admitted session/quality owners. Use remaining safe memory for graph-cache allowance, capped by policy, before deciding whether the baseline needs partial residency.

When the complete baseline fits with the working bound, preserve it and shrink optional graph caching. When it does not fit, retain existing partial-baseline admission, minimum runnable expert coverage, demand loading, and dynamic pressure handling. If mandatory owners cannot fit, fail startup with the measured breakdown. Never spend the host reserve or promise memory twice.

Construct and bind the final immutable-capacity bank once. A provisional bank-resize API is unnecessary for this slice. Unused capacity is an admission promise, not physically allocated RAM. Observed allocator high-water from a few startup shapes cannot safely release that promise for shapes not yet visited. If future provisional allocation is used, fence and retire its owners before final admission, and retain the derived bound for all remaining phases.

Existing bank-aware graph eviction should discard reproducible cached graphs before a cache miss allocates its required graph. It must preserve canonical KV, slots, and feature tails. Current prefill allocation failure explicitly fails a request; it does not automatically reduce the chunk and retry. Therefore cache sizing must cover admitted working shapes rather than rely on an unimplemented smaller-chunk fallback. Do not describe explicit allocation failure as transparent recovery.

## Required qualification

CPU tests should prove:

- External weights/cache are excluded, while temporary tensors and views retain correct allocation lifetimes.
- Sizing and execution use identical topology for each supported class, including capture and output requirements.
- Phase overlap, shared versus per-slot owners, kernel scratch, and backend/page alignment are counted exactly once.
- Compressor boundaries, history buckets, q1 through maximum verification width, and chunk tails are included.
- Arithmetic overflow, unsupported geometry, and insufficient working capacity fail clearly.
- Full-baseline-first planning preserves the host margin and existing safe partial-residency fallback.

Then extend existing small random-model GPU fixtures to compare planned charges with actual simultaneous bank peaks, force graph eviction under a constrained bank, and verify exact continuation and other-slot state after rebuilding. Include a deliberately undersized bank to prove deterministic denial without corrupted canonical state. These bounded tests precede one full-model qualification; neither successful tiny tests nor a single measured high-water establishes a universal bound.

## First code slice: verification arena estimate

Start with one result: the arena bytes for the production, non-hybrid paged fused verifier at an explicitly supplied shape. This is not yet a complete bank bound and must not change admission. Prefill extraction, phase aggregation, and final capacity selection follow only after this estimate matches execution.

The proposed interfaces are:

```cpp
struct VerificationGraphShape;       // Positions, lane/slot geometry, capture and outputs.
struct AdaptiveFfnGraphBindings;     // Typed tensor handles; no expert payload access.
struct VerificationTopology;         // Owns CPU metadata, graph and named handles.
VerificationTopology build_verification_topology(
    const VerificationGraphInputs &, const VerificationGraphShape &);
VerificationArenaEstimate size_verification_topology(
    const VerificationTopology &, ggml_backend_buffer_type_t);
```

Define these in a focused `deepseek4_verification_topology.h` and implement beside the existing fused builder. `VerificationGraphInputs` borrows typed model/cache tensor metadata and immutable geometry descriptors. Its lifetime must cover topology construction and sizing; the result owns all newly created metadata. It explicitly supplies HC mirror tensor descriptors, rather than invoking mirror loading. Production supplies its real descriptors; startup constructs matching descriptors from validated checkpoint metadata. Hash routing and adaptive binding presence remain explicit topology inputs, not inferred from whether data pointers happen to exist.

`AdaptiveFfnGraphBindings` should centralize the existing pointer-table, format-table, usage-journal, observation-row and prefix-journal handles. Production and sizing use the same shape validation and binding helper in `build_moe_ffn` and the hash-routed branch. Sizing supplies their real types/shapes/strides as external descriptors; it must select the existing `ggml_ds41_adaptive_ffn` operation. Falling through to expanded gate/up/down matrix operations because pointer tables were omitted would measure a different engine. No new FFN arithmetic or route evaluation belongs in this slice.

Split `ds4_build_fused_verify_graph` into ownership/materialization, topology, and allocation stages. Move mirror reads, mapped snapshot-buffer binding, pinned upload allocation, and device work outside topology. Keep the existing projection, MLA, FFN, HC, capture, snapshot-copy, and output-building functions as the sole implementation. An explicit external destination descriptor is sufficient to build snapshot copy nodes during sizing; only production binds its mapped payload.

### Allocator extension

Add a sizing-only companion to `ggml_gallocr_reserve_n_size` accepting an explicit set of externally owned tensor roots. The allocator's local ownership test treats those roots and their views as external without writing `tensor->data` or `tensor->buffer`. Its existing lifetime simulation, backend allocation-size callback, chunk limits, and in-place alias rules remain authoritative. External storage cannot be reused for temporary in-place outputs unless the current production alias rules also allow that operation. The companion never installs backend buffers and must not leave ownership annotations behind when the allocator is reused.

This avoids fake addresses, fake device buffers, and runtime flags on checkpoint tensors. The extension is limited to allocation simulation; ordinary allocation and graph execution retain their current contracts. Validate the external set against the graph, including externally owned snapshot destinations that are operation outputs rather than leaves.

### Smallest acceptance tests

1. A CPU graph with large external weights, external cache views and an external copy destination: estimate excludes their payload, includes real temporaries, preserves tensor data/buffer fields, and cannot overwrite external inputs through a newly chosen alias.
2. The same allocated small graph versus explicit-external simulation: exact arena/chunk sizes agree using the same backend size rules. Reusing the sizing allocator with a different external set has no stale annotations.
3. A tiny adaptive verifier builds identical ordered operations, tensor geometry, binding slots and outputs from production bindings and metadata bindings. Require adaptive FFN nodes, observation/prefix journals and capture nodes; reject an accidentally expanded MoE graph.
4. HC and immutable tensor readers are unavailable in metadata mode; constructing and sizing still succeeds. An unsupported hybrid/scheduler profile is rejected rather than estimated by the simpler path.
5. A bounded fixture compares estimated arena size with production allocator reservation for q1 through q5, shared-reader layers, compressor boundaries, and snapshot destinations. This qualifies arena estimation only; backend kernel scratch and overlapping phase owners remain separate work.

Keep this first change independent of the successful 12 GiB experiment. Until prefill and complete simultaneous-owner accounting are implemented, the estimate is diagnostic evidence and cannot safely replace the bank's execution reserve.

### First-slice implementation

`deepseek4_size_paged_verification()` now runs the existing fused builder in a non-executing sizing context. Callers supply validated model/cache tensor metadata and explicit adaptive, Engram, hash-routing and capture facts. It uses the production adaptive FFN binding helper and operators. HC scale placeholders change only non-executed arithmetic parameters; no checkpoint scalar payload is read. The public result exposes sizes and counts, not an executable graph.

The allocator companion accepts explicit external roots, including registry-owned tables outside the checkpoint context and snapshot destinations created inside the graph. No tensor payload pointers or buffer fields are fabricated. Metadata backing capacity and used metadata are reported separately. The CPU fixture compares q1 through q5, ratios 1/2/128, Engram/hash routing and retained-prefix journals against ordinary allocation after binding genuine CPU buffers. This establishes CPU allocator equivalence for those graphs. The independent HIP oracle now qualifies normal-profile topology and arena equivalence. Complete phase coverage and backend pool scratch bounds remain separate gates before changing admission.

Backend capability is now an explicit sizing input resolved through the same backend-name classification used by production. It is not inferred from the metadata model's null backend. The independent native fixture separately builds production and metadata graphs and compares ordered node/source geometry, operation parameters and actual HIP arena sizes for q1–q5 and ratios 1/2/128. These normal-profile cases passed; the mapped branch is asserted active. An optional legacy F16-raw/segmented combination reached an existing production assertion, and an alternate tiny geometry did not select the intended segmented path. Neither is qualified here. Sizing explicitly rejects F16-raw verification rather than claiming those optional cases are supported. The original same-graph CPU allocation oracle remains accounting evidence, not independent branch-fidelity evidence.


### Prepared checkpoint descriptors

`PreparedModelDescriptors::load()` consumes the completed prepared GGUF and its official checkpoint catalog. It checks their source identities, declared tensor ranges, required operator shapes and embedded Engram metadata. The physical loader and factory share model parsing, tensor binding and adaptive journal definitions; paged-cache creation and description share their tensor-definition helper. The factory owns only GGML metadata, with every payload and buffer pointer null. It automatically supplies adaptive, Engram, hash-routing and backend facts to the verifier sizing API, and exposes the same model metadata for prefill sizing.

The CPU test builds a sparse prepared artifact, sizes a verifier from it, and rejects mismatched provenance, missing tensors and truncated data ranges. The actual prepared 40-layer artifact also passes a header/catalog-only probe. No weight, expert or Engram row is read, and no physical cache or device allocation occurs. This is the descriptor input to planning; normal startup admission still uses its existing execution reserve until all phases and simultaneous owners are bounded.

### MTP graph owners

The draft and context-projection arena estimators now call their serving topology
builders without payload allocation. Independent CPU/HIP fixtures compare graph
structure and real arena allocation. Draft metadata and its staging owner remain
live with the target; projection keeps eight graph slots plus one shared stage.
Sizing must sum retained graph owners even though their execution is serialized.
The estimators expose these pieces separately and do not claim a complete MTP
working bound. Persistent projected windows are already a different admission
bucket; head/Markov graphs and kernel scratch still need their own coverage.

`PreparedDSparkDescriptors` supplies the corresponding MTP input from the prepared draft GGUF and the same catalog identity. Physical and metadata-only loading share the draft metadata parser, tensor binder and shape/contract validator. The resolved backend class explicitly selects serving's HIP flash-attention policy; a null metadata backend cannot silently select another graph. All immutable draft tensors remain in `core.ctx` with null payloads. Draft weight bytes, draft/projection graph pools and persistent projected windows remain separate owners; constructing these descriptors reserves none of them.

### Normal MTP graph-owner aggregation

`size_mtp_graph_working_set()` consumes prepared draft descriptors, the target's actual output tensor metadata, a validated trailing window and the actual backend buffer type. Its supported profile is serialized, unsplit, fixed projected context without overlap probes or diagnostic taps. It retains the draft arena/metadata/stage maximum, the maximum for each of eight projection-cache slots, one shared projection stage, and the reachable greedy and fallback-step head caches. It enumerates every projection width through the window and every reachable candidate/confidence output shape. Normal sampled sessions use greedy draft proposals; the dormant top-K/sampling-head API has no runtime caller and is excluded.

The fallback candidate-hidden copy and full logits coexist with the transient hidden-to-logits graph; the result includes that overlap rather than counting those values as part of the admitted request slab. Fixed draft padding/mask/HC vectors are separate capacity owners. Their fill-assign paths allocate exact fixed capacities on this libstdc++ build, verified in the CPU fixture; allocator headers/usable-size padding and small control objects still require physical-consumer accounting. Immutable weights, projected windows, feature tails, request slabs and kernel pools remain excluded to avoid duplicate charges.

The sparse CPU fixture and actual prepared target/draft header probes passed. CPU and HIP buffer-type rules both report 306,475,612 bytes retained plus 37,855,232 transient bytes, totaling 344,330,844 named bytes for the official 128-row window. The HIP probe initializes a backend solely for allocation-size rules and never allocates weights or graph payloads. This is a graph-owner component result, not the final bank capacity or an inference benchmark.

### Startup execution aggregation

`size_startup_execution_working_set` combines the authenticated target and MTP descriptor owners for the qualified two-slot DS4.1 profile. It reserves the compact 4,096-row prefill envelope, shared HC mirrors once, the active verifier working set and the reachable draft/projection/head graph owners. Target/draft source identities and capture layers must agree. The result leaves canonical paged KV, retained prefix state, session windows/target rollback and immutable model weights to the existing startup-plan buckets.

One serialized backend pool is charged as the maximum transient plus the maximum per-evaluation retained memo across prefill, verifier and MTP. The verifier's already included pool charge is removed first; the MTP named total already excludes it. Incomplete backend coverage returns a reason and no consumable execution floor. This requires draft/head execution on the same serialized target backend; alternate draft placement is outside this profile.

The unchanged 1 GiB opaque platform reservation remains inside the floor. It covers the existing qualified control/backend bookkeeping residual, including small prefill control vectors and MTP graph-allocator/vector malloc overhead that named payload estimates exclude. It is reserved ownership, never free cache capacity, and normal runtime qualification must still enforce its residual bound. Explicit verifier history/control/allocator estimates remain named rather than being silently charged to that residual. Engram hash constants/token-map storage are separately derived and rounded from the actual metadata hasher. No admission behavior changes in this producer.


## Physical startup re-admission

The loader retains the exact derived execution floor alongside its selected
prefill row ceiling. After target weights, routing adjustments and Engram
metadata materialize, and before creating the mandatory bank or paged KV, the
backend releases unused libc heap pages and samples host/cgroup headroom again.
Already materialized target weights are represented by that sample. The full
future workspace bank, shared MTP weights, session/quality reservations and the
unchanged 8 GiB host guard must still fit.

Before allocating target weights, the loader also tries the authenticated
2,048-row topology when the 3,072-row floor would require partial baseline
coverage. It releases temporary metadata before refreshing the admission sample.
The smaller floor can preserve full coverage or increase the admitted baseline;
partial coverage remains available when even that working set does not fit.
Post-materialization re-admission then applies when the loader established full
coverage.
If the admitted 3,072-row topology no longer fits with complete baseline coverage,
startup derives the same authenticated graph-owner bounds at the existing
2,048-row topology. A fresh physical sample reports whether it preserves complete
baseline coverage. The smaller topology is also selected if partial coverage
remains necessary, reducing the deficit that ordinary MTP admission must cover.
It
updates the execution floor, kernel-pool ceiling and prefill row ceiling together
before binding owners. Context capacity, two serving slots, KV encoding,
speculation and compact expert coverage are preserved. Fixed KV, checkpoint,
transport and MTP workspace buckets do not shrink. When complete coverage cannot
fit, existing bounded partial-residency admission remains the fallback and is
reported without bypassing its physical allocation checks.

This changes actual graph topology rather than lowering a guessed memory
allowance. The opaque platform reservation receives no assumed physical credit;
tracking any physically materialized portion of that allowance remains separate
accounting work. Metadata sizing checks both supported tiers without reading
weight payloads. End-to-end coverage and throughput still require a normal
integrated run after review.


## Sharing the serial prefill arena with Engram apply

Qualified staged prefill now lends its existing attention/FFN allocator to device
Engram apply at 64 or more rows. The HC-post residual must be a verified view of
the stager's independently owned canonical residual. The runner additionally
rejects an unallocated residual or any payload overlapping the borrowed arena.
The borrow is local to the call; Engram never stores or frees that allocator.

Before borrowing, execution fences prior users and invalidates cached FFN graph
borrowers. An allocation epoch participates in their reuse signature. Every
Engram chunk completes and invalidates native graph references before its graph
metadata is retired, including failure paths. The updated external residual is
the only output that survives. Normal HC graph storage, KV, journal/capture
owners, pinned lookup keys and background readers retain their own lifetimes.
The existing stager layer fence still precedes scheduler yields and MTP/decode
work on other cache owners.

The producer uses the maximum of shared attention, FFN and eligible Engram
all-temporary bounds, rather than adding an independent large Engram bound.
It retains the independent Engram bound for 6–63-row tails whose HC-post path
cannot borrow canonical storage, and keeps all metadata, host staging, kernel
scratch and mandatory coexistence buckets. It does not replace conservative
all-temporary estimates with smaller allocator peak estimates.

The physical-allocation ownership CPU test passes and the changed production
translation units compile. A model-free actual Engram fixture covers allocator
replanning, release/destruction, invalid residual rejection and F32/BF16 affine
outputs. GPU execution, authenticated metadata sizing of the new floor and a
normal full-model residency/throughput run remain pending integration review;
no performance improvement is claimed by this change alone.


Engram graph metadata also uses the active pinned GGML environment. One admitted
`HostGraphBuffer` mapping is retained per runner/backend/pool and reused across
chunks and private/borrowed arena transitions. Context controls come from the
pinned metadata pool. Internal arena release does not discard that mapping. Public cache release,
backend/pool replacement and runner destruction fence users and retire native
graph references before returning its physical ticket. CPU and other non-admitted execution retain
the existing external-vector fallback. This closes an accounting/pinning gap in
the already-reserved Engram metadata class; it adds no startup allowance.

The CPU actual-runner fallback and allocator-ownership tests pass. The GPU fixture
now binds the real workspace provider and pinned environment, checks one host
metadata reservation per runner, observes the corresponding locked-memory growth,
and verifies physical-ticket retirement after runner teardown. Execution of these
new admitted-metadata assertions remains pending the incremental production build.


## Integrated shared-arena qualification

Source `811b54f` passed the nine focused CPU admission, ownership and pressure
checks and the authenticated HIP metadata sizing check. The actual Engram GPU
fixture passed after `a1a7721` made its HIP placement initialization explicit;
GDB reported normal process exit. It verifies private/borrowed transitions,
F32/BF16 affine arithmetic, pinned metadata reuse and complete physical ticket
retirement. Evidence is in `~/.cache/ds41-runs/engram-sharing/`.

The authenticated execution floors are 12,522,930,176 bytes for 4,096 rows,
10,740,600,832 bytes for 3,072 rows and 8,975,048,704 bytes for 2,048 rows.
The 3,072-row floor is 1,593,872,384 bytes below the preceding independent-arena
bound. These are reservation bounds, not measured throughput. A normal-policy
full 64K run with continued decoding, concurrent requests, cancellation and
strict shutdown is running from `engram-sharing/server/run.py`; its terminal
results are required before claiming integrated performance or lifecycle success.


The prefill index-selection carrier is bounded by the widest execution step,
with the runtime's existing 10,240-column minimum. It stores each query's selected
indices/candidate blocks across that step's layers; index values describe global
history, but historical context positions do not require separate carrier
columns. The stager passes its current chunk row count and offsets suffix views
within that chunk. Decode, continuation and concurrent evaluation use their
current query counts.

The producer now calls the same column-policy helper as the actual carrier
owner. At 73,728 context with 512 index selections and 2,048 candidate blocks,
this corrects its reservation from 754,974,720 to 104,857,600 bytes: 650,117,120
bytes (620 MiB) of excess reservation, without changing a physical allocation, lowering
host reserve or granting opaque-memory credit. A real CPU carrier/view test
covers chunk ceilings, repaired tails, continuation/decode/concurrent query
widths and ordinary growth beyond the stager's bounded family. Revised
metadata floors and integrated 4,096-row throughput require qualification.


The integrated selection-owner fix (`c9bd3f5`) passes the real CPU allocation
fixture and authenticated HIP sizing for all tiers. Execution floors are
11,872,813,056 bytes (4,096 rows), 10,090,483,712 bytes (3,072), and
8,324,931,584 bytes (2,048). Evidence: `~/.cache/ds41-runs/selection-sizing/metadata.log`.
A fresh normal-policy 64K/lifecycle run is in progress under `selection-sizing/server/`.
The corrected bound preserves the actual carrier, precision, concurrency and host
reserve; its throughput effect remains unqualified until that run completes.
