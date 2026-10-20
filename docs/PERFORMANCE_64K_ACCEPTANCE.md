# 64K performance acceptance and architectural work

> Latest live Lucebox-derived path: **484.56 prefill / 11.765 strict decode TPS**
> after 65,553 uncached input tokens, with resident compact experts and background
> native FP4 upgrades. Decode passes; prefill remains below 500. These are different
> arithmetic/checkpoint paths from the older native reference results below.
> See [current measurements, invariants and limitations](DECODE_FIRST_EXECUTION.md).

> Historical native-reference checkpoint: completed native64K benchmark **175.00 prefill /0.5074 strict decode TPS**.
> Actual prefill-layer and post64Kdecode profiles are now available. See
> [benchmark/profile report and target budgets](CHECKPOINT_BENCHMARK_PROFILE.md).
> Historical results below are retained as evidence, not the latest rates.

The adaptive runtime must measure **at least 500 tokens/s full uncached prefill and 10 tokens/s decode after at least 65,536 input tokens**. Short warm component tests do not satisfy either requirement. Use the frozen source-review prompt, zero reused prefix, at least 128 generated tokens, actual decode-forward count excluding the first prefill-supplied token, and a fresh-server confirmation. Each benchmark request is limited to 600 seconds. Manual launch only.

A later native-FP4 pilot using packed decoding and32768-row expert chunks was
stopped after126.64s at layer9. It produced no completed prefill/decode TPS.
One-layer random-data isolation and byte-bounded prefetch now guide the next
iteration; see `docs/FAST_ITERATION.md`. The native pilot and the completed
external-FP2S diagnostic below use different expert representations.

Latest completed adaptive64K diagnostic:215.24prefill TPS and0.846strict decode
TPS with the experimental unapproved external FP2S base. Later fused/grouped
changes have component evidence; they do not yet have completed64K acceptance.
Routine iteration now follows`docs/FAST_ITERATION.md` and uses synthetic KV and
bounded weight pools; reserve full runs for final correctness/performance gates.


The existing Lucebox engine `5da14bb` already measured 501.25–502.76 prefill TPS and 11.41–11.64 decode steps/s using the calibrated ROCMFP2S-IM1017 checkpoint. This proves feasibility for that precision/workload, not for the new adaptive engine or official-format quality. Preserve that checkout and its evidence. The current adaptive engine reaches only about 2.6 tiny-context warm decode TPS and 5 tiny-prefill TPS; there is no passing adaptive 64K result.

Prioritize architectural changes over small isolated speedups:

1. Replace per-row projections and per32 grouped accumulation with bulk matrix-core GEMMs for prefill. Benchmark saved actual expert inputs at representative per-expert batch sizes. Retain original weight encodings as canonical data; transient or bounded resident BF16 compute expansions change accumulation order and require numerical qualification. Fuse gate/up and activation preparation where useful. Expanded expert collections cannot fit in RAM and must not become an unbounded cache.
2. Batch expert dispatch across routed rows, avoiding repeated GPU-to-CPU synchronizations, dynamic `where` calls and Python work per expert. Reuse the existing fast engine's packed WMMA and route-indexed kernels rather than writing another scalar GEMV. The compiled execution interface must support immutable per-expert representation pointers and retain their leases through completion.
3. Replace tens of thousands of eager launches per decode token with a compiled layer or whole-target schedule, stable KV shapes, persistent workspaces and explicit graph replay boundaries. Source arithmetic comparisons remain required; exact source reduction association is not a reason to prohibit an explicitly measured alternative.
4. Make the working set fit: native main experts total roughly269 GiB, exceeding physical RAM. Evaluate a qualified compact base plus streamed native hot experts and bounded MTP/KV/workspaces. Report precision and quality changes explicitly. Current local FP2 calibration failures remain failures; do not silently relax their thresholds. A global quality/performance frontier is needed alongside conservative local selection.
5. Reuse fast attention, dependency-cone prefill scheduling, Engram I/O overlap and memory-lifetime techniques already qualified in Lucebox. Adapting the engine must preserve the requested adaptive behavior; running the old binary alone is not completion.

`experiments/check_bulk_expert_prefill.py` starts the bulk GEMM feasibility comparison using one real expert and captured inputs. It compares native, per32 grouped, transient full GEMM and resident fused gate/up GEMM. Repeated rows establish component performance and local numerical error only, not independent calibration coverage or full-model quality. Include conversion costs in transient timings and account for resident expanded bytes separately. Reject pathways that cannot plausibly meet the full-model budget before expensive full-weight trials.

At 500 prefill TPS, 65,536 tokens must finish in at most131.072 seconds. At10 decode TPS, the average decode-forward budget is100 ms. Decompose full-request elapsed time into compute, dispatch, Engram I/O, expert faults and memory pressure; summed kernel timings cannot substitute for elapsed TPS. Report strict decode separately from any MTP-assisted emitted-token rate.

## First bulk execution screen

Measured single real layer36 expert76, using nine saved routed inputs repeated to128/512rows. Median elapsed milliseconds (three repetitions):

| Rows | Native integer FP4 | Per32 grouped | Transient full GEMM | Resident fused gate/up GEMM |
| --- | ---: | ---: | ---: | ---: |
|128|43.74|27.06|2.39|0.905|
|512|166.97|101.49|4.52|2.389|

Transient includes expansion each call; resident excludes initial expansion and holds70,778,880 extra bytes for this expert. Both bulk modes differ in BF16 output elements, with complete-FFN NMSE about7.45e-9 relative to native on these inputs. This is not full-model quality approval. Evidence: `records/bulk-expert-prefill.json`. The bulk transient path is18–37times faster than native here, making it a materially larger opportunity than the preceding incremental work. No adaptive64K TPS claim follows from these timings.

## Integrated bulk mode admission

Manual experimental `--bulk-prefill-gemm --stable-routing` enables full GEMMs for both dense FP8 and native FP4 experts at initial prefill only. It uses the existing bounded dense cache and transient expert workspace, retains official weight bytes, and leaves decode/MTP verification on their existing native operators. It is mutually exclusive with the per32 grouped CLI options. This profile changes accumulation order and is **not quality-qualified or a new default**.

The57-token whole-target isolation (`records/bulk-target-prefill-isolated.json`) found substantial final distribution differences: expert-only TV0.0757, dense-only0.2899, combined0.1595, relative to native. All chose the same first token. Returning to native reproduced logits exactly (TV0), supporting repeatability of the comparison. These are numerical screens, not a benchmark establishing task quality. Times and expert disk-load counts vary strongly across the ordered runs; do not quote their ratios as controlled speedups. Combined prefill was7.99TPS on this short request, far below the64K target.

Source inspection also identified architectural restrictions: continuation chunks are currently limited to five tokens (verification), and continuation attention iterates token by token. Reference sparse attention separately loops over16-query/64-key blocks in Python. Simply increasing HTTP context allocation cannot produce a competitive64K prefill. A compiled, memory-bounded layer-major prefill and fused sparse attention are required.

An earlier official TileLang kernel compiled but failed launch. Its cached generated HIP uses shared-memory offsets exceeding140KiB, while this GPU has64KiB shared memory per workgroup. `experiments/ds41_attention_tiled.py` adapts the released64-key online algorithm to16-head groups and256-dimension slices with a smaller shared footprint. Qualification is pending; do not select it merely because it compiles. Original checkpoint code and the preserved Lucebox baseline remain unchanged.

## Fused attention: concrete compiler compatibility fix

The initial resized TileLang kernel launched but had NMSE0.226 on saved real inputs. Isolated QK GEMM matched within4.64e-14 NMSE; reduction output did not. TileLang0.1.10's HIP `AllReduce` hardcodes `warpSize=64`, so its shuffle with offset32 cannot combine distinct gfx1151 wave32 groups. An explicit gfx1151-only specialization for the64-to32 cross-wave step now uses the caller's shared workspace. This is scoped to this kernel via imported source; the installed TileLang package is unchanged. No unqualified kernels are enabled by default.

With that fix, two saved actual attention inputs pass at2.36e-9/2.90e-9 NMSE and exact repeatability. Shape tests cover a65,536-row KV buffer,512selected keys,1/128/1024queries, batch2,65/127/513-key tails, duplicate indices and all-invalid rows. All tested NMSE values are≤3.6e-9. Source64-key online softmax, BF16 unnormalized probability rounding, F32 accumulation and attention sink remain present. Weight/KV storage precision does not change.

The32-head/256-dimension/256-thread variant measured19.29ms for1024queries against109.23ms for the reference (~5.66×). The16-head variant took41.41ms. Single-query with a64K KV buffer took~0.091ms. These are synthetic attention component timings, **not actual model64K prefill/decode TPS**. Evidence: `records/attention-tiled-{probe,head16-shapes,head32-shapes}.json`.

Manual experimental selection is `--fused-sparse-attention`, with rocWMMA headers available through `CPATH=/home/llm-server/llm-lab/src/ds41-review/rocWMMA/library/include`. Compiled attention is invoked from eager host control; it is distinct from enabling whole-model Inductor. Dispatch/fallback tests pass and a short target run confirms120fused calls/zero fallback. Its final distributions differ from the eager reference (TV0.0961 at57-token prefill and0.1336/0.1966 on two teacher-forced decode positions, with a changed third argmax). Returning to native reproduces all three reference logits exactly. This is not global quality qualification; neither bit parity nor task quality can be inferred from the local error alone. Timings include unequal cache loads and compile overhead, so that target run is numerical admission, not a controlled throughput claim. Evidence: `records/fused-attention-target.json`.

## Batched native Engram I/O

`--batched-engram` retains official FP8/E8M0 table bytes on NVMe and returns the same BF16 lookup values. A native ordered row gather validates source metadata once per bounded batch, uses at most32reader workers, preserves duplicate order, checks shard metadata after reads, and hashes the complete owned result. Python no longer prepares two SQLite queries/stat checks and native slice owners per row. The new API is additive; ordinary tensor/expert reads retain the same validation helper.

For4096identical randomly distributed actual rows, an ordered Python/batch/batch/Python screen measured322.3/3.28/3.52/224.1ms, with identical payload SHA256. The matched warm comparison is roughly64–68×. Cold larger native batches take~0.60s for16384rows and2.11s for65536rows, demonstrating remaining NVMe latency rather than hundreds-of-times faster cold I/O. Evidence: `records/engram-row-batch.json`.

Batched embedding bounds each native read to65536rows; the initial long-prefill index admission is bounded by configured context×24hashcolumns (maximum4,194,304indices). It decodes native bytes in chunks and restores original ordering/masked zero behavior. Real GPU lookup tests match legacy BF16 values, cover65540rows across the native batch boundary, and reject access after close. Twenty core CTest groups and all sanitizer groups pass, including row-order/duplicate/lifetime, geometry, stale-source and concurrent-call coverage. Existing checkpoint-loader GPU regression passes. This removes one concrete long-prefill admission restriction; the new runtime still has no passing64Kmodel TPS result.

## Larger pilot and bounded indexer work

The first combined native-source8192-token pilot completed in207.72s (39.44prefill TPS), with15actualdecode steps taking25.75s (~0.583TPS). It is a direct token-prefix pilot with16outputs, not template-matched64K acceptance. It loaded14257experts during prefill and issued39040dense vendor chunks. These results remain poor and do not justify extrapolating the component speedups to model TPS. See `records/bulk-initial-8192.json`.

A further64K admission blocker is the released indexer's full `[batch,sequence,heads,compressed_context]` score tensor. Query tiling bounds transient score construction and selection, while retaining full Q/K projection batches, native quantization, source cache writes, causal positions and source/consumer candidate semantics. Component tests on the released Indexer implementation match exact selected indices, K caches and candidate masks for ratio1/2, candidate source and consumer cases. This is an opt-in path; real full-model numerical behavior and64K throughput are still pending. The workspace cap excludes persistent full candidate masks, Q/K tensors, returned indices and weights.

Larger dense chunks are also opt-in and bounded by scratch admission. On one8192-row32768×1280 projection,128/512/2048-row chunks took46.33/36.71/35.78ms. This is a modest component gain, not the primary plan for closing the remaining throughput gap.512rows matched the tested output;2048rows had2.04e-10NMSE. The next larger trial must address feasibility at64K rather than repeatedly qualifying tiny-context timing gains.

## First64K admission and hot-expert fallback defect

The first65,536-token native-source trial reached layer2, then failed because the BF16 projection adapter limited a launch to65,535rows. It produced no full prefill/decode TPS. Evidence is preserved as `records/bulk-initial-65536-first-admission.{json,log}`. The high-level BF16 adapter now splits independent rows across native launches, retaining per-row math;65,553-row BF16/F32 input/output boundary samples pass.

A more consequential defect was that ungrouped transient expert GEMM admitted the **entire** activation batch against scratch space. Large/hot expert batches exceeding512MiB fell through to scalar GEMVs. The new path expands weights once, tiles activation/GEMM work within scratch, and keeps large batches on GEMMs. Full returned output is separately allocated/accounted and is explicitly not included in scratch; the admission check reserves space for it. Non-viewable input flattening falls back before an unbounded reshape copy.

Actual expert76 with8192repeated real routed rows now takes51.26ms versus5.189s for the scalar fallback (**101.2× component speedup**).16384rows take97.90ms. Complete-FFN NMSE is7.47e-9 on those repeated inputs, with zero fallback and~253MBpeak scratch under the512MiBcap; the largest returned output is167.8MB. This does not establish model quality or64KTPS. Grouped projection and dense-cache regression tests pass. Evidence: `records/hot-expert-chunks.json`.

A dependency-cone planner is also implemented and CPU-tested in `python/ds41_prefill_plan.py`. It retains the full prefix through the final global KV source and then computes only raw-window dependencies of the final output window. Starts are rounded backwards to avoid missing inputs at alignment boundaries.405geometry cases and24integer toy graph/cache comparisons pass. The planner is not yet integrated into model execution, so no speedup is claimed. This remains a major architectural opportunity already demonstrated in the earlier fast engine.

## Cut off the inadequate native-only64K trial

After the row-limit/hot-batch fixes, the native-source64K candidate had already spent236.73s by entry to layer19. Even zero time for all remaining work would cap its full prefill below276.85TPS. It was interrupted cleanly rather than spending the remaining600s on a clearly inadequate path. No completed prefill/decode rate is claimed. Evidence: `records/bulk-initial-65536-cutoff.json` and the incomplete trial JSON/log. Its loaded execution revision was674f651; later source edits were separate from that running process.

This rules out this native-only, per-expert host-dispatch configuration for the500TPS target. Native main experts occupy268.95GiB, so this path also streams weights the earlier compact engine kept resident. Closing the gap needs grouped packed matrix-core expert dispatch and a measured mostly-resident mixed-precision working set, in addition to suffix pruning. The existing fast `mix-wmma-moe.cu` is a concrete reusable kernel source: it gathers expert-sorted routes, dequantizes packed tiles into LDS and processes many experts in one launch. It should be reused/adapted rather than adding more scalar projection variants.

## Suffix execution admission and replay limitation

Opt-in `--suffix-prefill` now uses the dependency plan during cold text initial prefill, while ordinary decode remains on the existing path. It requires bounded index scoring and currently excludes MTP/compiled host control. It retains full encoder/global-KV sources; raw ring placement, logical RoPE positions, causal index selection and route/sample positions are handled explicitly for the retained suffix. Full-logit/image/small/continuation calls fall back to the original execution. The1024-token component/whole-target sequence is **not a fidelity pass**: the strict byte-replay assertion on its final full-reference repeat failed.

All three tested teacher-forced tokens match. Suffix final-distribution TV was2.60e-5/1.73e-4/1.01e-3; full-reference repeat itself drifted8.51e-6/2.32e-4/5.33e-4. All tested non-window persistent caches remain exact; window caches differ in both suffix and full-repeat runs. This records a baseline reproducibility limitation and prevents claiming exact full-model equivalence. It does not alone establish task-quality loss or identify which operator causes the drift. The candidate is experimental, not a new default. See `records/suffix-prefill-target.{json,log}`.

At1024tokens the plan executes37376rather than40960query rows; the time131.31vs124.11s includes unequal disk/cache loads and is not a controlled speedup. At64K the planned query reduction is much larger, but has not been measured end-to-end. Source/candidate index selection, including nonzero logical query offsets, passes a separate small exact test. Route metadata scope/restoration tests pass.

## Existing calibrated resident-base investigation

A header-only inspector confirms the downloaded calibrated GGUF has120main expert projection tensors, all uniform signed FP2S type107, totaling169,869,312,000bytes (158.20GiB). It has no learned-codebook sidecar dependency for these experts. The current compact decoder can read their bytes unchanged; this is storage compatibility, **not automatic precision approval**.

On saved layer36expert76/181inputs, the calibrated release's complete-FFN NMSE is0.2168/0.2240 versus0.2293/0.2255 for the local uniform quantizer. These are two experts and one request, not independent held-out cohorts or model quality. The calibrated release does not pass the existing0.05local error gate on these cases. A lower-precision baseline experiment must explicitly report this tradeoff rather than silently publishing these bytes as locally qualified upgrades. Evidence: `records/calibrated-{resident-base-header,base-expert}.json`.

## GPU-visible host mapping feasibility

`mapped-weights` builds a small optional HIP/DLPack component that maps **only an explicit weight range**, registers those pages for GPU access, and exposes an owned CUDA/ROCm byte tensor. It is not wired into normal serving/cache policy yet. The original file is private-mapped: the temporary-file test verifies that an accidental tensor write does not edit its backing file. DLPack owns a native reference after the creating handle closes. Final release currently synchronizes the GPU before unregistering; that conservative prototype behavior must not be mistaken for a fast asynchronous eviction implementation.

A real3,686,400-byte calibrated expert projection is read directly from the file mapping by the existing GPU operator, with bit-identical results, zero additional Torch CUDA allocation for weight storage, and a passing nondefault-stream/release test. Warm single-row component time is~0.218ms mapped versus0.171ms ordinary device allocation (~27%slower here). This is a small feasibility test, **not full158GiB resident-base validation, a DRAM bandwidth benchmark, or model TPS**. Memlock is unlimited in the tested process. Source/library fingerprints are recorded in `records/mapped-weights-probe.json`.

This gives a concrete way to investigate physical-memory residency beyond the normal Torch device allocation budget, consistent with the earlier fast engine's host-spill approach. A production cache must still budget physical pages together with dense/MTP/KV/prefill workspace, preserve immutable version/event lifetime, respond to pressure, validate source identity, and qualify both quality and performance. No full-base pinning or new autostart has been performed.

## Routed packed WMMA prototype

A standalone adaptation of the existing Lucebox `mix-wmma-moe.cu` now accepts
independent expert pointers and gathers routed BF16 activations directly. It
supports official native FP4/E8M0 or the existing uniform signed FP2S bytes and
writes BF16 output directly. The matrix fragment/route tiling comes from the
existing kernel; the reference source, revision, hash and licenses are preserved.
It is not yet selected by the model host.

Twelve component cases cover native/compact weights, inactive experts, route
tails, gate-style repeated-token gathering and down-style per-route inputs.
Against BF16 vendor GEMM, observed NMSE is≤5.7e-10 with finite output. At1024input
tokens/eight experts/top2, the128-route variant takes6.34ms(native gate),
5.02ms(compact gate),6.27ms(native down). The64-route variant is slower. These
numbers exclude route preparation, input quantization and model execution and
are not64K/model rates. Packed decoding and prefetching still need comparison
with the original optimized implementation before rejecting or promoting it.
Evidence: `records/routed-wmma-probe.json`.

Packed BF16 decoding replaces per-element floating-point table work in the
routed prototype. The same12cases still pass with unchanged error.128-route
component times improve from6.34→4.65ms(native gate),5.02→3.33ms(compact gate),
6.27→4.75ms(native down). Earlier results are preserved in
`records/routed-wmma-v0.json`. This is still an isolated projection; prefetching,
route preparation, complete FFN and host integration remain pending.

## Grouped routed FFN and cache integration

The packed WMMA adapter now implements the complete routed FFN, rather than
isolated projections: one input quantization shared across gate/up, expert-sorted
route tiles, compiled SwiGLU/routing, one hidden quantization, down projection,
ordered FP32 accumulation and shared-expert addition before BF16 rounding.
Mixed native FP4 and compact FP2S groups execute into disjoint route slots.
This preserves the precision manifest; it does not lower any expert's precision
or change routing. Grouped matrix accumulation remains experimental numerics.

Seven synthetic cases pass with maximum NMSE 3.60e-7 and exact candidate replay.
The reference now explicitly selects the best existing integer-FP4/vector-FP8
NativeOps profile, rather than comparing decode against the default scalar
profile. At1024tokens/eight experts/top2, native FFN measured29.58→19.52ms
(1.52×), compact1208.56→9.09ms(132.99× relative to its scalar adapter), and mixed
586.94→11.01ms(53.29×). Small compact batches can be slower; a tiny test measured
0.724→1.056ms. These measurements include route preparation and compiled
pointwise work but exclude disk/model execution. Earlier2.3×native timing was a
separate run; neither is an end-to-end64K result.

The model can explicitly enable this path with `runtime.enable_routed_wmma()`.
Main-model prefill batches≥32rows use it when all selected immutable payloads
fit the expert budget. Existing sequential execution remains available for
smaller batches, draft/MTP and insufficient residency. One shared completion
event protects every selected version, including partial submission on error;
leases retire after event registration. Descriptors retain tensors only during
the call. Route journals, provisional sample capture and shared-expert ordering
remain in place. This is opt-in, with grouped batch/projection counters.

A real-source two-expert1024token cache probe passes at1.85e-10NMSE and measures
19.30→14.86ms(1.30×), including descriptor validation and cache dispatch. It
checks shared completion events, zero leaked pins, exact low-budget sequential
fallback and complete payload retirement. All22core CTest groups pass. Evidence:
`records/routed-ffn-probe.json` and `records/routed-cache-probe.json`.

These gains alone do not establish500/10TPS. Native268.9GiB expert streaming
remains structurally unsuitable for a187.9GiB machine at that target. The next
major step is an explicitly qualified mostly-resident compact base, grouped
execution and native hot upgrades; pressure reclamation and workspace/MTP/KV
memory must share the physical budget. No64K pass is claimed.

The first integrated1024-token native-only pilot was manually interrupted after
seven completed layers (67.07s by the end of layer6); no complete prefill or
decode TPS is reported. Its grouped acquisition initially omitted the existing
bounded IO lookahead, which has now been restored. That run must not be used as
a definitive optimized64K comparison. It nevertheless provides no reason to
spend another long native-only64K trial before addressing residency. The small
real-cache regression is rerun after the fix and now also injects a failure
after GPU submission to check event protection and lease release. Evidence:
`records/routed-initial-1024.{json,log}`. The earlier native64K cutoff remains the
actual64K feasibility evidence;1024-token rates are not extrapolated to64K.

## External compact-base admission through the real cache

`ExternalCompactStore` now registers imported release experts under their own
`rocmfp2s-lucebox-im1017-import-v1` identity. Records retain canonical whole native-expert
payload hashes, release file identity, projection offsets/shapes and compact
payload hashes. They explicitly say `quality_approved=false`; the local quantizer
identity is never assigned to these bytes. Registration is an experimental
precision assignment, not an idle-quality-policy approval or a new default.

On admission the normal pool verifies the canonical native source hash, then
checks the immutable release record and all three payload hashes. HIP-visible
owned mappings supply the FP2S matrices without a separate Torch device weight
copy. The same cache payload budget, immutable leases, grouped completion events
and pressure eviction now protect these mappings. File replacement/mutation,
invalid geometry, reserved scale codes and source mismatches are rejected.
The current mapping destructor still synchronizes GPU completion before
unregistering; this conservative prototype can add eviction latency.

A real-source mixed test passes: one mapped compact expert plus one native expert
at1024tokens has1.083e-9NMSE versus sequential execution of the **same** weights.
The compact weight admission adds zero Torch CUDA allocation bytes; payload
residency is still charged by the pool. Bad canonical provenance is rejected,
pins retire, and zero-budget reclamation releases all payload. This is neither
compact-vs-native quality nor a full158GiB residency/64K throughput result.
Evidence: `records/external-base-cache-probe.{json,log}`. A bounded GGUF reader is
now shared by the inspector and runtime. Three CPU tests cover payload/layout
identity, unsupported/truncated formats and changed/replaced files;23core CTest
groups pass.

Full-base provenance preparation is running separately from inference. The new
complete-manifest loader checks the envelope hash, release identity, all expert
IDs/counts and each immutable record. Atomic batch precision publication changes
one epoch only after every canonical identity is verified; stale expected values
or a bad clock publish nothing. Six precision-manifest unit tests and a384-expert
CPU fixture pass (including duplicate, incomplete, corrupt and forged-approval
rejections). Startup/native source hashes are whole-expert hashes, despite being
exposed through each cached part's metadata; standalone gate-only tensor hashes
are explicitly not interchangeable. Manual preparation/candidate commands and
memory/quality limits are in `docs/EXTERNAL_COMPACT_BASE_EXPERIMENT.md`.

The candidate driver now samples Linux/process/DRM/Torch memory counters per layer
and records mapped payload residency separately. Grouped cache phase timings are
host wall (including blocking IO/validation), explicitly not kernel durations.
The machine reports171,798,691,840bytes(160GiB)GTT and536,870,912bytesVRAM; the first
resident experiment uses a136GiBexpert budget to leave room for canonical dense
weights, KV and prefill work. A mapped pointer does not prove that all158GiBplus
other allocations can fit. Whole-expert hash scope was also checked directly
against the prior real-source probe; a gate-only hash is different as expected.

All15,360external experts are prepared and the complete checksummed manifest
passes validation. Preparation took733.03s, reading288,777,830,400native bytes and
169,869,312,000compact bytes to establish provenance. No model inference or full
weight residency is claimed by that preparation. ManifestSHA:
`1399bc177f6fd917479ea6ba53f28e2a1102ce3b52596957689cf58eb50d5cac`.

Grouped FFN dispatch is now token-tiled at8192rows. Descriptors/leases persist
across chunks; per-chunk gate/up/hidden/down buffers retire instead of expanding
the entire64K×top6workspace at once. Shared-expert computation uses the same row
chunk before ordered BF16 output reduction. A257-row boundary test on1024real
native-expert inputs matches the unchunked output exactly; mixed mapped/native
regression still passes at1.083e-9NMSE and bad provenance is rejected. Evidence:
`records/routed-cache-probe.json`, `records/external-base-cache-probe.json`.

A resident-base64Kcandidate is being launched with136GiBexpert budget, fixed
warming, grouped8192-row FFNs, bounded indexer, fused attention and experimental
suffix prefill. Startup includes a128-token smoke+one decode step, followed by
KV reset. Weight warming GPU-touches the mapped data and records a checksum;
no prompt/KVprefix reuse is allowed. Startup and inference have separate timing,
and each inference request is capped at600s. The initial64Kpilot requests16tokens;
it cannot satisfy the128-token/fresh-server acceptance requirement even if its
provisional rates look promising. Source/library fingerprints accompany results.

## Full warming descriptor failure and correction

The first resident pilot completed canonical verification but stopped during
weight warming before any smoke/prefill/decode inference. Its last progress
checkpoint had1152experts warmed; no TPS exists. Each native mapping retained an
open descriptor after `mmap`, making the4096descriptor limit inadequate for tens
of thousands of projection mappings. Evidence is preserved as
`records/external-initial-65536-fd-failure.{json,log}`.

The mapping now closes its descriptor after a successful `mmap`; the kernel VMA
retains file lifetime. Open/mmap failures also include their system error text.
A GPU regression holds256live DLPack mappings under a73descriptor soft limit,
with descriptor count9→9, and verifies data after creator closure and file unlink.
The real mapped/native cache regression still passes. No root change or higher
user descriptor limit is needed for this fix. Evidence:
`records/mapped-descriptor-limit.{json,log}`.

## Fused selected-expert decode FFN

A second standalone operator adapts Lucebox's block-strided matvec and fused
 gate/up design, rather than running all single-token experts through scalar
projections. One layer input quantization is shared by all selected experts;
gate/up/SwiGLU/routing are fused, then hidden quantization is shared before the
down projection and ordered reduction. Native BF16/FP8 activation interfaces and
BF16 gate/up rounding remain explicit. Pointer-table groups support mixed native
FP4/compact FP2S. The reused source, revision/hash and licenses are preserved.

Six synthetic cases pass (maximumNMSE8.27e-10, exact candidate replay). At actual
5120/2304dimensions and six selected experts, native reference3.179→1.296ms
(2.45×), compact5.217→0.608ms(8.58×), mixed4.208→0.928ms(4.53×). These are resident
complete FFNs including quantization and reduction, but exclude descriptor
admission, disk and the rest of the model. They are not64KTPS. Evidence:
`records/routed-gemv-probe.{json,log}`.

The opt-in grouped cache now selects this operator for one-token main-model
calls; short multi-token/MTP paths keep their existing execution. Per-projection
validation proofs belong to the immutable expert module and are reused while
resident; they retain no other expert. Group descriptors remain ephemeral and
one shared completion event protects all uses. A real mapped/native test with
reversed expert order and unequal routing weights has exact decode output versus
sequential execution. Its two-expert total cache/FFN timing is1.508→1.140ms,
smaller than the synthetic six-expert gain because it includes cache/descriptor
work. All admitted modules disappear after zero-budget eviction. Prefill NMSE is
4.66e-10 in this changed-routing test; the compact weights remain unqualified
against native precision. Evidence: `records/external-base-cache-probe.json`.

## Resident warming succeeds; full attention allocation stalls

After the descriptor correction,12800compact experts(141,557,760,000payload bytes,
131.84GiB)warm successfully under the136GiBexpert budget. The128-token smoke
completes(39.53s prefill,1.55s single decode sample), followed by KV reset. The
single decode includes cold setup and is not a throughput/quality qualification.

The actual64Krequest stalls inside native GPU allocation during layer0, with
process swap increasing into tens of GiB. It was terminated withSIGTERM; process
exit143and idle GPU allocations were confirmed. No root reset was needed and no
completed64Krate is reported. The partial evidence is preserved in
`records/external-initial-65536-memory-failure.{json,log}` and
`records/external-initial-65536-memory-stall.json`. Python SIGINT was pending while
the process was in native code, so a Python-only alarm is insufficient to enforce
the benchmark's wall-time cap in this failure mode.

NativeAttention previously projected all64Kqueries and materialized full attention
output before output projection: with128heads×512dimensions, each BF16tensor is
8GiB. An opt-in query/output-projection tiler now retains full QR/KV/index updates
and slices only independent attention queries and their output projection. It
also keeps individual attention launches below the grid's65535query limit.
Three small random attention submodels, using the real fused kernel, have exact
outputs/cache comparisons with zero fallbacks. Additional Torch peak allocations
are11.81→3.09MB,24.69→6.32MB and11.97→6.04MB for their tested chunk ratios. These
are submodel memory tests, not full-model quality or64Kthroughput. Evidence:
`records/attention-query-chunks.{json,log}`.

Two iteration safeguards are now prepared. A guarded source-verification cache
checks all48real headers/file identities in~22ms and only reuses expert hashes
previously verified across equal before/after source states. Six unit tests reject
changed/replaced files, corrupted headers/proofs and wrong manifests. CPU
assignment control-flow tests(with a clearly mocked payload reader)verify cold
reads, reuse, forced revalidation, corrupt-proof fallback, fresh-reader cleanup and
no precision publication after a hash mismatch. Real full-model cache creation/
restore is still pending. Evidence: `records/source-proof-{real-headers,assignment}.json`.

An external pidfd inference watchdog is tested against a child blocked in a native
C sleep, plus cancellation and normal parent exit. It complements Python's alarm
and writes separate hard-deadline evidence. All25core CTest groups pass. These
safeguards improve iteration/recovery; they are not token-rate improvements.

Consumed FFN intermediates now retire before later phases on the same owning
stream. A32K/top6actual-dimension random FFN compares against source revision
16aa919: extra Torch peak6,647,904,256→3,057,580,032bytes(54.0%reduction), with
bit-identical output. This permits wider32768-token FFN batches without keeping
all phase buffers live. Wider batches reduce route-tile padding versus8192rows;
no full-model TPS improvement is inferred yet. Evidence:
`records/routed-workspace.{json,log}`. The seven original FFN cases still pass.

The fused decode operator also passes real saved inputs from layer36experts76/181,
nine routed rows each, at both native and existing release precision. Maximum
NMSE versus the same-weights reference is1.60e-10;184,314of184,320output values are
exact. This validates arithmetic on those captures, not compact-vs-native quality
or independent held-out calibration. Evidence: `records/routed-gemv-capture.{json,log}`.

The next pilot uses128GiBexpert budget,2048-row attention queries and32768-row
FFNs. Its startup compares whole and chunked attention at two teacher-forced
positions before KV reset. A fresh real native-source verification creates the
guarded reuse proof; future cache replay still needs a real restart check.

## Query-tiling smoke rejection and matched-GEMM isolation

The128-token whole-model startup gate rejected the first bounded-attention run:
prefill distribution TV0.036246 exceeded the provisional0.02limit; the following
teacher-forced decode TV was0.001634. Both argmax tokens matched82/8508. No64K
inference began and no64K TPS is reported. Evidence is preserved in
`records/external-initial-65536-attention-gate-failure.{json,log}`.

That smoke compared128-row vendor GEMMs with64-row GEMMs as well as changing
query tiling. Real native FP8 projection tests at layers0/20/39 confirmed tiny
BF16 changes for differing GEMM shapes (up to1.43e-9projection NMSE in these
random-input cases), while repeated full projections and all nine matched64-row
GEMM/query comparisons were bit-exact. See
`records/attention-projection-chunks.{json,log}`. This isolates a confound; it
does not prove the whole-model TV is solely due to it. The next startup check
holds dense GEMM tiles at64rows for both reference and candidate, then restores
2048dense/query tiles for64K. The TV threshold is unchanged; full-model replay
must still pass. Small-input projection agreement is not model quality approval.

The subsequent whole-model matched-geometry replay passed **exactly** on both
teacher-forced positions: all129,280logits per position equal, TV/KL/NMSE zero.
It reused the guarded native-source verification proof on a fresh runtime.
`records/attention-chunk-matched-smoke.{json,log}` preserves the evidence. This
qualifies the tested query-tiling comparison only; imported FP2S quality and64K
numerics/performance remain separate gates. Its extra256-token cold request
loaded2116experts and is explicitly not a competitive throughput result.

The pilot has an optional `--profile-decode` switch: after timed output samples,
it records one extra forward at the resulting context position, exports a
compressed Chrome/Perfetto trace, and reports grouped kernel counts/time plus
expert loads. Instrumented elapsed time and that extra token are excluded from
TPS/output IDs. Kernel time sums remain distinct from request elapsed time.
