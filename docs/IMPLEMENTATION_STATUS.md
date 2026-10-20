# Implementation status

> Latest live Lucebox-derived path: **445.82 prefill / 11.668 strict decode TPS**
> after 65,553 uncached input tokens, with resident compact experts and background
> native FP4 upgrades. Decode passes; prefill remains below 500. These are different
> arithmetic/checkpoint paths from the older native reference results below.
> See [current measurements, invariants and limitations](DECODE_FIRST_EXECUTION.md).

> Historical native-reference checkpoint: completed native64K benchmark **175.00 prefill /0.5074 strict decode TPS**.
> Actual prefill-layer and post64Kdecode profiles are now available. See
> [benchmark/profile report and target budgets](CHECKPOINT_BENCHMARK_PROFILE.md).
> Historical results below are retained as evidence, not the latest rates.

The complete accepted design is [ADAPTIVE_RUNTIME_PLAN.md](ADAPTIVE_RUNTIME_PLAN.md). Completion requires the integrated runtime and real model validation, not just component tests or a fake HTTP backend.

Engram prefetch is now an explicit request-scoped option. Actual64Klookup
isolation measured18.16s cold versus1.26s warm for651227rows. Bounded raw-row
lookahead reuses the unchanged native decoder; warm component overlap, real GPU
row/batch-boundary checks, short released-model exact replay and pressure pause/
recovery pass. Select manually with `--engram-prefetch-mib 512 --batched-engram`.
Cold mixed IO with expert streaming and real long-context TPS are not yet proven.
See `docs/FAST_ITERATION.md` for evidence, scope and current outstanding gates.

Latest real native64Kpilot was stopped early after126.64s at layer9 because
latency was clearly below the requested goal; it has no completed TPS result.
Fast isolation now separates expert-layer cold/load/dispatch costs from resident
compute. A real384-expert layer on random64Kinputs replays in~1.9s resident;
first-load calls include storage and first-use setup. Increased IO concurrency
shows a candidate acquisition benefit on separate cold layers. A count-only CPU
prefetch budget defect is fixed and validated with real384-expert streaming.
Manual IO worker/window controls are available; defaults are unchanged. These
are diagnostics and component fixes, not complete adaptive-runtime acceptance.

Latest native-FP4 prefill component: packed-pair decoding reduces the full-sized
random routed FFN screen from201.68to150.27ms (1.34x), with unchanged source
weights and exact outputs. All65536byte/scale combinations match the original
decoder; small mixed-format/tail cases and released-weight synthetic64K replay
pass. Select explicitly with `--routed-wmma --routed-fp4-decode pair`.
The fastest current synthetic64K verification candidate remains uniform small
GEMV plus probe-only fixed dense projections:0.768s for five evaluated positions
plus draft seeding. These are component/synthetic-state results. Actual full64K
500prefill/10decode TPS, learned MTP acceptance and broad adaptive quality remain
unverified. See `docs/FAST_ITERATION.md` for artifacts and limitations.

Fixed-shape dense BMM is now a probe-only candidate: it pads1..5rows to a constant
vendor matrix geometry and gives2–4x5-row component gains, with slower single-row
calls. A released-weight synthetic512gate passes exact logits/features/caches
and MTP rollback. Five warm evaluated positions plus draft seeding take0.807s
as a chunk versus1.904s sequentially in that profile, using12.24GiB of derived
BF16 weight copies. This is not accepted-output TPS or a matched cross-profile
comparison. Serving integration, pressure-safe math fallback, quality and64K
acceptance remain open. Evidence: `records/released-chunk-fixed-dense.json`
and `docs/FAST_ITERATION.md`. Small routed tile tests did not justify changing
the existing128default.

Routed execution: the mixed single-token GEMV / chunk WMMA configuration failed
released-weight replay, so batched MTP now rejects that combination. Uniform
WMMA (`--routed-decode wmma --routed-small-batches --routed-wmma`) passes exact
synthetic512prefix logits, features, cache and draft replay checks. Five warm
positions take1.797seconds sequentially or1.041seconds as a chunk, with no expert
loads. These are evaluated positions plus draft seeding, not accepted-token TPS.
Warm traces and projection dimensions identify routed FP4 and dense FP8 as the
largest GPU costs. Quality, pressure fallback, real64K rates and the complete
runtime acceptance remain open. See `docs/FAST_ITERATION.md` for artifacts/limits.

Released-weight synthetic-state integration now passes using all three native
MTP stages and the real streamed main expert cache. It exposed an existing
Engram batch-reduction rounding defect in both old/new verification chunks;
per-token Engram execution during verification fixes it. Logits, decisions,
features, all target/draft cache bytes and draft replay are exact in the tested
512prefix/five-position case. Initial prefill is unchanged. A no-weight Engram
probe reproduces the defect and checks the fix; failed diagnostics remain in
`records/`. This is not text-quality,64K throughput or faster-adapter approval.
Evidence/limits: `docs/FAST_ITERATION.md` and
`records/released-chunk-synthetic-kv.json`.

Small-model MTP/control integration now passes with batched chunk indexing:
actual runtime forward/draft/transaction/context methods and both greedy
verifiers match exact logits, features and cache bytes through acceptance,
rejection, EOS, truncation, injected failures and two interleaved contexts.
The random resident three-layer/one-draft fixture takes~4–5seconds and avoids
released checkpoint loading. Evidence: `records/chunk-mtp-transactions.json`.
It does not qualify streamed experts, released-model quality, learned acceptance
rate or64K performance. Released-weight integration and final acceptance remain
open; see `docs/FAST_ITERATION.md` for the next bounded test.

Late-chunk indexing: optional `--batched-chunk-index` batches ratio1 source/index
work while preserving causal masks and sequential window/attention updates.
The random full-sized64K/5row block measured14.92to6.64ms versus the prior
selected-KV path (25.10ms original native block). Outputs/caches are exact in
the tested block; separate candidate-source/consumer tests match sequential IDs,
masks and appended caches. Kernel count fell965to282between the recorded block
profiles. Dense adapters now exclude unqualified indexer projections. Short
integrated MTP/rollback, full quality and500/10TPS acceptance remain pending;
these are component measurements, not a new full-model rate.

Selected-KV incremental work: `--selected-kv --fused-sparse-attention` avoids
copying the entire compressed prefix per decode token by gathering only selected
rows with Inductor. A full-sized synthetic attention block with64K resident KV
measured6.16to4.27ms at1row and24.69to16.86ms at5rows including the earlier dense
adapters. Gathered outputs match adapter-only outputs exactly; mutable caches,
batched/strided/masked inputs and fallback tests pass. Two prefill/dispatch CPU
tests, four calibration tests and16serving regressions pass. This is optional
component evidence, not new model TPS or completed model-quality qualification.
Current traces and limits are documented in `docs/FAST_ITERATION.md`.

Latest incremental work: opt-in `--dense-decode` shares the grouped decode
cache with FP8 attention query/output projections. Synthetic production dispatch
measured2.42x/4.05x/3.33x at5rows for wq_a/wq_b/wo_b and1.24x for1row wo_b.
Long-prefill fallback and pressure reclamation checks are exact;4CPU binding
tests and16serving regressions pass. See `docs/FAST_ITERATION.md` and
`records/dense-decode-candidates.json`. These are component gains, not new model
TPS. Full64K performance, model quality and adaptive-runtime acceptance remain
open; the next larger performance target is host/launch overhead rather than
assuming projection improvements alone close the gap.

| Requirement | State | Evidence or next gate |
| --- | --- | --- |
| Native tensor catalog and exact expert reads | Component implemented | 96,085 tensors/48 shards; native main/MTP expert reads independently hash-checked; malformed catalog/source and concurrent-reader tests pass |
| Native BF16 FP8 FP4 kernels | Native storage, integer FP4 and vector FP8 paths implemented | Component and short warm model checks preserve tested outputs; wider prefill, broad numerical qualification and competitive performance remain pending |
| Routing collection and locality simulation | Bounded real routing and request retention integrated | Accepted-route journals and locality/retention components exist; representative workload coverage and end-to-end cache benefit remain incomplete |
| Async expert cache and actual memory reclamation | CPU/GPU caches and pressure controller integrated | Leases, completion events, actual release, shrink and guarded transitions tested; long-running adaptive stress acceptance remains pending |
| Official-precision target execution and disk-backed Engram | Native-format target and NVMe Engram integrated; broad qualification pending | Released 40-layer target generates/replays short text; full teacher, quality and long-context evaluation remain pending |
| Native MTP and state rollback | Resident draft, rollback and batched verification implemented | Native replay, rejection/EOS/error recovery and short accepted-output measurements pass; initial MTP HTTP integration passes below; broader quality/acceptance and long-context performance remain pending |
| Mixed formats and live promotion | FP2S/FP4 streaming plus opt-in local initial selection/refinement implemented | Old execution during delayed loads and immutable replay pass; positive selectors use synthetic fixtures and tested released FP2 candidates fail quality limits. Additional tiers and acceptable model quality remain pending |
| Server-owned quantization and idle adaptation | Bounded capture, preparation, held-out calibration and guarded idle updates integrated | Immutable artifacts, request-separated validation, expiry and bounded nomination retries tested; representative real-model adaptation and global quality remain incomplete |
| HTTP streaming concurrency and cancellation | Manual OpenAI-compatible greedy/MTP server and adaptive-controller wiring integrated | JSON/SSE, interleaving and cancellation pass in tested profiles; stress, long contexts and acceptable multi-stream latency/TPS remain pending |
| Linux pressure response and resource admission | PSI/cgroup controller integrated; latency problems remain | Real-cache control and admission tested; pressure recovery still causes substantial request delays |
| Useful prefill and decode performance | Exact warm improvements measured; absolute throughput inadequate | Current short warm native target reaches roughly 2.57–2.60 decode TPS; competitive cold, sustained and long-context throughput remains pending |
| Manual launcher documentation and completion notification | Manual launcher implemented; completion pending | Foreground-only serving scripts exist; integrated acceptance audit and final completion notification remain pending |

## Performance reference

**Acceptance target: ≥500 full uncached prefill TPS and ≥10 decode TPS after ≥65,536 input tokens.** See [architectural work and measurement gates](PERFORMANCE_64K_ACCEPTANCE.md). The adaptive runtime has not met these targets.

The latest exact warm profile combines integer FP4, guarded vector FP8, stable
source routing and ordered HC. Two matched A/B/B/A short target tests measure
2.57–2.60 strict decode TPS versus about 2.24 for the preceding combined profile,
with exact logits, actual vector dispatch and no warm expert loads. Their 5/10-token
prefills measure 4.56–5.08 TPS. These tiny warm tests do not establish long-context,
MTP or cold-request throughput. See `records/fp8-vector-integrated-target.jsonl`.

The existing different-precision Lucebox configuration measured 501.25–502.76 full uncached prefill tokens/s and 11.41–11.64 actual decode steps/s at 65,553 input tokens. These numbers are a comparison point, not performance results for this new runtime. Benchmark requests remain bounded to 600 seconds; component tests precede full model runs.

## Implemented native storage foundation

`tools/build_catalog.py` inventories all native tensors and validates complete main/MTP FP4 projection/scale coverage, FP8 scale layouts, payload extents and source paths. It reads headers, not the 510 GB checkpoint payload. Prior full-download hashes are recorded as prior verification, not claimed as newly recomputed. A SQLite catalog is published atomically and is reproducible from the original files.

The C++ `ExpertStore` loads exactly one expert's three packed matrices and scales with pread, checks source size/mtime and header hashes, and returns an immutable buffer with source identity and SHA256. It does not convert weights, preload Engram tables, or map the whole model. Shared readers support concurrent main/MTP loads. Tests cover malformed/truncated input, incomplete experts, incorrect scales, invalid IDs/paths, stale source files, corruption, atomic failed replacement and concurrent reads.

Actual main layer 0 expert 0 and MTP stage 2 expert 127 each read 18,800,640 bytes. Their payload hashes match independent direct reads using original safetensors headers. The approximately 8.5–9.8 ms probe results include allocation and hashing on buffered reads; they are not cold NVMe bandwidth or inference TPS measurements. Records: `records/native-catalog.json`, `records/native-expert-independent-check.json`, `records/component-tests.log`.

## Implemented asynchronous cache core

`ExpertCache` reserves pending payload bytes before scheduling loaders, deduplicates concurrent requests for a representation, and publishes only complete immutable versions. Loading a higher tier never automatically changes the active assignment: callers atomically publish one or more ready keys at an execution boundary. A snapshot pins its selected versions across later publications. Pinned versions cannot be evicted to pretend memory was freed; budget shrink reports excess until references retire. Cooperative load cancellation drains the allocation before releasing its reservation, and shutdown joins workers. Pending-load metadata is bounded to 64 jobs.

Eight deterministic C++ scenarios cover stalled promotion with a usable lower-tier snapshot, explicit publication, old/new epoch lifetime, multi-expert atomicity, cancellation before/during loading, shrinking while loading, LRU, duplicate requests, conflicting reservations, oversized/invalid payloads, IO failures and shutdown. Alternate FP2/FP4 test payloads are synthetic bytes for lifetime/state validation; no real lower-tier quantizer or inference kernel is implemented yet.

The real native-cache probe loads three official FP4 experts (56,401,920 payload bytes) through the asynchronous cache, then shrinks it to zero. Process RSS changed from 7,245,824 to 65,851,392 and then 9,437,184 bytes; resident payload accounting returned to zero. This establishes CPU-buffer release for this allocator/run, not reclamation of HIP native/pinned slabs or file-cache pages. Release and AddressSanitizer/UndefinedBehaviorSanitizer builds pass all three test groups. Records: `records/native-cache-reclaim.json`, `records/cache-tests.log`, `records/asan-tests.log`.

The scheduler still needs to retain leases through actual GPU completion, implement request ownership around shared-load cancellation, choose promotion policies, and provide quantizer/native-format execution and HTTP serving. These component results are not a completed adaptive model runtime.

## Native operator semantics discovered

[Native operator contract](NATIVE_OPERATOR_CONTRACT.md) records the official activation quantization and scale behavior. In particular, native FP4 experts internally consume block-quantized FP8 activations even though the surrounding hidden-state interface is BF16. Their gated intermediate is routed/scaled before BF16 conversion and the down-projection activation quantizer. The next operator implementation must preserve these details; a BF16 dense GEMM alone is not an exact substitute. The storage/cache tests alone make no operator or full-model fidelity claim; separate operator qualification is recorded below.

## Native format and GPU operator components

`native_formats` provides BF16 round-to-nearest-even conversion, E4M3 encode/decode, E8M0 scale decoding, E2M1 FP4 decoding, official per32 FP8 activation quantization and a scalar FP4 linear oracle. C++ tests cover all finite BF16 round trips, every FP8 encoding and halfway ties, native FP4 values, scales, activation blocks and projection checks. Release and ASan/UBSan builds pass all four test groups.

The independent CPU PyTorch 2.8 reference comparison matches all672activationcodes,21scales,252FP8midpointcases and133BF16projectionoutputs exactly. It runs in the isolated `.venv-reference`; the old lab ROCm PyTorch environment fails to import due to missing `libmpi_cxx.so.40` and was left untouched. NumPy is not required by these checks. The CPU reference environment is a test dependency, not a serving requirement.

The HIP probe reads actual main layer0expert0 native FP4 matrices/scales and executes official-style FP8 activation quantization plus a per32-scaled F32-reduction GEMV with BF16 output. Gate/up each check2304outputs and down checks5120; all9728outputs match the scalar reference bit-for-bit on the fixed random BF16 input vectors. Quantization codes/scales also match exactly. No weights are requantized or expanded into a resident BF16 expert collection.

31-sample GPU-event medians: gate0.171078ms, down0.157638ms, up0.163758ms; activation quantization0.00552ms per tested vector. These are first reference kernels and warm resident single-projection measurements, excluding disk/allocation/upload. They are not optimized GEMM, full-expert/model timings or inference TPS, and do not establish NVIDIA TileLang bit parity. Source/content and binary fingerprints are in `records/native-operator-provenance.json`. The subsequent sections record completed gated expert arithmetic, batched reference projections and native FP8 dense components. Native full-model teacher checks still remain.

### Complete native expert component

The native expert probe now executes input FP8 quantization, official packed FP4 gate/up, clamped F32 SwiGLU with the routing multiplier before BF16 conversion, hidden FP8 requantization, and native FP4 down projection. The cache publishes the official expert and the probe retains its snapshot through GPU completion. All intermediate arrays and all 5,120 final BF16 outputs matched the scalar reference bit for bit for routing weights 0, 0.125 and 1.5 on main-layer 0 expert 0. Complete six-kernel GPU event medians were 0.571–0.608 ms, excluding disk reads/upload. These are untuned single-expert component measurements, not model throughput.

Independent CPU PyTorch validation matched 448 routed/clamped SwiGLU BF16 outputs, 448 next-stage FP8 codes and 14 scales over seven routing weights. Release and ASan/UBSan suites passed; explicit malformed shape, nonfinite activation/route, negative route and invalid clamp tests cover the new CPU operation. Records: `records/native-expert-gpu.json`, `records/swiglu-torch.json`, and `records/native-expert-provenance.json`.

GPU storage is still temporary probe staging alongside the CPU cache payload. This does not yet implement GPU residency accounting, event-retained cache storage, full-model attention, quantized fallback tiers, MTP or HTTP serving. Next integration requires a device-storage adapter and native model execution, followed by full-model correctness/performance validation.

### Reusable native GPU execution and lifetimes

`NativeDeviceExpert` uploads one immutable original FP4 expert into one HIP allocation without converting its format. It validates projection ranges, payload sizes and scale codes, and exposes source identity and representation key. Upload completes before publication; the original CPU lease is not retained afterward. `NativeExpertRun` owns its stream/workspace and retains the device version through completion. Dropping an operation synchronizes its own stream before releasing workspace or weight references. CPU/cache/HTTP callers need no HIP types in this interface.

The device lifetime test runs two concurrent streams against a shared expert, frees CPU-cache payloads while both operations retain the device version, checks 10,240 BF16 outputs against the scalar oracle, and verifies that payload accounting returns to zero after actual HIP release. A separate operation is destroyed without retrieving its result to check safe draining. Invalid routes, shapes, NaN input and absent upload versions are rejected. Evidence: `records/native-device-lifetime.json`. This is asynchronous component execution, not yet a GPU cache with LRU/budget admission, batching, or model serving. Allocating a stream/workspace per operation is a correctness starting point; scheduler integration must pool them before throughput claims.

The initial mixed host/HIP build failed at runtime with a HIP kernel-registration assertion. Compiling both translation units as HIP fixed registration; the failed command was not a numerical kernel failure.

### Native FP8 dense projections and bounded tensor reads

The checkpoint reader now supports exact bounded byte slices of arbitrary native tensors, with the same source header/stat/path checks as expert reads and a 256 MiB per-read allocation bound. The real query projection and its scales were independently compared with direct reads using original safetensors headers. An actual 256-byte Engram embedding row and its eight scale bytes were likewise hash-verified at row 123,456 without loading the 98 GB table. This is a row-reading primitive, not yet the complete Engram lookup/hash/convolution implementation.

The dense FP8 oracle and HIP GEMV preserve per32 activation scales and per32x32 weight scales. The real layer-0 query-A projection (1,280 outputs, 5,120 inputs) matched all BF16 outputs exactly; its reference-kernel median was 0.102639 ms with weights resident, excluding IO/upload. Independent PyTorch checks matched 245 dense outputs across the 32-row scale boundary, plus the existing FP4 and activation fixtures. Release and ASan/UBSan suites passed, including slice-bound errors, unknown tensors, corrupt source ranges, FP8 malformed scales/codes and weight tile indexing. Evidence: `records/native-fp8-gpu.json`, `records/native-fp8-torch.json`, `records/native-tensor-independent.json`. Batched optimized dense GEMM, attention and full-model native execution remain pending.

### Official PyTorch execution-host bridge

The existing ROCm PyTorch build (`2.13.0+git733fca1`, HIP `7.2.53211`) now imports and runs on the GPU using private runtime dependencies under `cache/dependencies`. No system packages or original Python environment files changed. OpenMPI 4.1.6 is restored from a signature-verified Arch artifact; the missing hipSPARSELt, rocprofiler SDK and AQL profiler libraries are extracted from AMD's ROCm 7.2 repository with pinned SHA256 checks. `tools/bootstrap_native_python.py` reproduces this private setup and `scripts/native-python.sh` selects it per process. The earlier import failure remains true without this wrapper.

`libds41_native_ffi.so` exposes allocation-free, asynchronous borrowed-buffer operations on the caller's HIP stream. `python/ds41_native.py` supplies PyTorch tensor validation, format/shape checks and stream lifetime recording without depending on the PyTorch C++ ABI. The existing native FP4/FP8 projection kernels now support batch rows; this is batched reference GEMV, not an optimized GEMM or a prefill performance claim. Fixture validation matched 672 FP8 activation codes, 21 scales, 133 FP4 outputs and 245 FP8 outputs exactly; a nondefault stream matched all 378 projection outputs after input references were released.

`python/ds41_official_kernels.py` bridges the official checkpoint's kernel call signatures. The original `inference/model.py` Expert class and linear dtype dispatch execute unchanged against real main-layer-0/expert-0 packed weights, matching all 15,360 BF16 outputs over routing weights 0, 0.125 and 1.5. This supports an execution-host direction that reuses the official model structure while keeping adaptive storage separate. At that commit only Expert execution was integrated; the subsequent section records the added reference attention/HC/KV operations and small Transformer checks. Released-model loading, MTP, GPU expert budgeting, mixed tiers and HTTP still remain. Evidence: `records/native-ffi-torch.json`, `records/native-official-expert.json`, and dependency/provenance records.

### Attention, hyperconnections and compositional Transformer execution

The official kernel bridge now implements FP4 activation/KV quantize/dequantize, hyperconnection mixing/Sinkhorn normalization, and sparse online attention as PyTorch correctness operations. FP4 supports group16 compressed KV with E4M3 scales and group32 indexer values with E8M0 scales, with nearest-even midpoint handling and the official minimum scales. Sparse attention preserves 64-key online normalization, BF16 rounding of unnormalized probabilities before value accumulation, the attention sink, duplicate indices and all-invalid rows. Gathered intermediates are bounded to 16 query positions and 64 keys rather than materializing the whole context's gathered values at once.

Independent scalar checks cover signed FP4 ties, zero/minimum groups, varied scales and both block sizes/scale encodings; all packed codes/scales and dequantized BF16 values matched. HC outputs agree with scalar normalization math. All 3,264 sparse-attention BF16 values matched the scalar blockwise oracle, including masked rows, an empty index list, multiple KV blocks, a query-chunk boundary and varying sink biases. This establishes the tested reference arithmetic, not NVIDIA TileLang hardware bit parity.

An unchanged original official Transformer with two small random-weight layers, four experts/layer and two selected experts executes through the bridge. Full 16-token prefill and a 3-token prefill followed by 13 teacher-forced decode calls produce matching final logits in separate tests for compression ratios 0, 1 and 2 (recorded NMSE in each result). The tests include an 8-token ring wrap, shared compressed KV/indexer state, and an unfinished compression group carried into decode. The initial test failure was from the official module's assumption that its caller sets the default device to CUDA; the host test now establishes that execution context as the official generator does.

These are compositional random-weight checks, not the released checkpoint, Engram, MTP, adaptive expert scheduling or HTTP serving. The PyTorch attention/HC/quantization implementations are deliberately reference paths and are not yet fused/tuned or qualified under torch.compile. Next is released-checkpoint loading with native representation adapters and the adaptive cache, followed by full-model numerical and throughput checks. Records: `records/native-model-primitives.json` and `records/native-official-transformer-compression{0,1,2}.json`. DeepSeek's MIT attribution is retained in `third_party/licenses/DeepSeek-MIT.txt`.

### Validated reader/cache connected to the PyTorch host

`ds41_store_ffi` exposes the existing C++ reader and asynchronous CPU cache through a versioned C ABI (`include/ds41/store_ffi.h`). `python/ds41_store.py` binds bounded tensor slices, asynchronous native expert loads, explicit publication, epoch snapshots, independent expert leases, administrative cancellation, budget shrink and cache statistics. Close waits for in-flight native calls on a shared Python handle; reads can overlap without losing ownership protection. A snapshot/part has independent ownership, so releasing the original request or expert cannot invalidate a consumer. C++ exceptions become Python errors at the boundary.

Standalone reads can expose zero-copy CPU tensor views: the tensor's buffer retains the native owner after its store/slice wrapper disappears. Cached expert parts instead produce private writable tensor copies, preserving the immutable cache payload. Uploads to GPU complete before the temporary host view is released. Hash metadata explicitly distinguishes tensor-slice SHA256 from whole-expert SHA256. These bindings currently expose the implemented official FP4 representation; they do not pretend that FP1/FP2 codecs exist.

The original official Expert test now obtains all six native parts through asynchronous C++ cache loading, publication and a snapshot rather than independent Python payload IO. One source load is recorded; after GPU upload all resident CPU cache payload is reclaimed, and all 15,360 BF16 output values still match the qualified reference. This connects the storage/cache and execution components. GPU copies are currently owned by PyTorch outside the CPU payload budget; integrated GPU cache admission/eviction and total-memory accounting remain required.

Six host ABI tests cover exact bounded reads after store closure, error propagation, independent pinned parts/snapshots during budget shrink, concurrent requests sharing a single load, closed handles and close/read races. All five release and ASan/UBSan test groups pass. The Python shared-library sanitizer test preloads ASan; interpreter leak detection is disabled for that Python process, while the standalone C++ test groups retain their normal leak checks. Actual-checkpoint tensor tests verify zero-copy owner retention/release and isolated cached CPU copies. Evidence: `records/store-ffi-tests.log`, `records/store-ffi-asan-tests.log`, `records/store-ffi-tensor-ownership.json`, `records/store-ffi-official-expert.json`.

The subsequent section records bounded dense/Engram loading components; full-model assembly and shared GPU expert residency remain required. The server, MTP, live mixed tiers, idle requantization and good end-to-end TPS are still unproven and pending; no completion notification has been sent.

### Bounded released-checkpoint loading and disk-backed Engram modules

`python/ds41_checkpoint.py` adds `NativeCheckpoint`: metadata plans come from the catalog, while every payload range still passes through the validated C++ reader. Dense materialization requires an explicit caller admission limit, copies original encoded bytes in bounded chunks (64 MiB default), and verifies that dtype, shape, total size and source identity agree with the plan. `NativeLinear` stores original packed FP4 or FP8/E8M0 buffers without a persistent BF16/F32 expansion. Its payload bytes are exposed for the future model admission controller; the caller still owns aggregate GPU budgeting.

`DiskEngramEmbedding` implements the official single-device embedding behavior using NVMe row reads. It deduplicates IDs within a lookup, reads values/scales through a bounded worker pool, dequantizes selected rows to BF16, and masks out-of-range IDs to zero. It holds no resident table parameters and has no persistent user-space row cache. Input count and concurrent lookup admission are bounded; excess work is rejected. Shutdown cancels queued reads and drains running readers. Payload IO counters exclude source-header verification, filesystem readahead and OS page-cache activity; they are not a cold-disk bandwidth measurement.

The Python native-handle bridge now uses concurrent borrowed calls rather than holding a lock throughout pread. Close waits for active borrows; a barrier test proves native calls can overlap, and close/read ownership tests still pass under ASan/UBSan. Seven host ABI tests now run with the original core suites.

Actual released query-A weights (6,553,600 encoded bytes) upload in seven 1 MiB-bounded reads and match the SHA256 from an independent original safetensors read. Five widely separated rows of the 101,377,628,352-byte layer-1 Engram table/scale pair require only 1,320 payload bytes and match all 2,560 output BF16 values. The original released `Engram.forward`, with its 157,440,000-byte native FP8/E8M0 projection and original BF16 gate weights, also runs against the disk module: all 40,960 outputs match the independent resident-row oracle, including an unchanged masked token. No full table is materialized.

Small-checkpoint tests verify chunk boundaries, allocation rejection before IO, duplicate/masked IDs and empty lookups. A deterministic close race verifies one running read drains, three queued reads are canceled, a second lookup is rejected by admission, and both shutdown and the canceled request return. Release and sanitizer suites pass. Records: `records/checkpoint-loading.json`, `records/checkpoint-loading-real.json`, `records/checkpoint-official-engram.json`, `records/checkpoint-engram-shutdown.json`, and the associated host/sanitizer logs.

Full released-Transformer assembly, shared GPU expert cache/policy, MTP, mixed tiers, idle quantization, HTTP serving and end-to-end performance are still pending. These component paths are reference implementations; none establishes good full-model TPS or torch.compile performance.

### Budgeted GPU expert versions and cache-backed released MoE

`python/ds41_gpu_experts.py` connects asynchronous native CPU reads to an exact-FP4 GPU residency pool. It reserves payload bytes before upload, publishes only completed immutable versions, and provides explicit leases. Ready hits can proceed while another expert uploads. Bounded prefetch slots overlap CPU loading with current work. Eviction follows LRU order but skips pinned, failed or GPU-in-flight versions; completion events cover partially submitted operations as well as successful expert calls. Budget shrink reports excess until those uses retire. Optional reclaim returns unused PyTorch allocator blocks. CPU staging and GPU payload budgets remain separate; this is not yet the aggregate Linux/KV/workspace memory governor.

`CachedMoE` retains the original Gate and native shared expert, computes every selected routed contribution in the original ascending-expert accumulation order, and applies routing inside the expert before down-projection activation quantization. It can wait for unpinned in-flight weights to retire when a cache miss needs their space. This is exact mode: no routed expert is omitted, rerouted or served at a pretend lower precision. Real FP1/FP2 representations, mixed-tier publication and background GPU promotion still need implementation.

A released layer-0 two-token MoE prefill selects 11 distinct experts (six per token). With capacity for only two experts, the pool loads all 11, evicts nine, and matches all 10,240 BF16 outputs from the original MoE with those experts resident. The shared expert remains official FP8/E8M0. The original Gate still performs its reference F32 score calculation, including a temporary `.weight.float()` conversion; removing that temporary with a numerically validated native adapter remains performance work, not a claimed optimization in this result.

A separate real-expert test checks pinned-budget rejection, a ready hit, pending GPU work on a second stream, and replacement that waits for the completion event. Shrinking while the event is pending keeps the payload resident and reports excess; subsequent retirement/reclaim releases exactly 18,800,640 active tensor bytes and 20,971,520 PyTorch allocator reservation bytes in this run. Reference outputs match in both streams, and a second expert's zero-routed output is zero. This demonstrates actual allocator release in the isolated test, not a complete system-wide pressure response. Source CPU buffers retain their independent bounded cache lifetime.

Evidence: `records/gpu-expert-pool.json`, `records/gpu-cached-moe.json`, and `records/gpu-experts-provenance.json`. Tests use real source experts and real GPU completion events. These are correctness/resource tests, not model TPS benchmarks. Full released-Transformer assembly still needs native adapters for grouped output projection and BF16-stored/F32-output head/dense operations, followed by generation/teacher checks. MTP, mixed tiers, idle quantization, HTTP and useful end-to-end throughput remain pending.

### Native special dense adapters and first released text-target assembly

`Bf16Dense`/`Bf16Head` and a HIP BF16-weight/F32-accumulator operator support BF16 or F32 inputs and BF16 or F32 output. F32 inputs are not rounded to BF16. The released head remains stored in BF16 and emits F32 logits without allocating an expanded F32 weight matrix. Four dtype combinations pass exact binary-fraction fixtures with a non-32-aligned input tail. Against strict F32 reference arithmetic, 4,096 sampled released head rows give NMSE around 5.0e-13 (BF16 input) and 1.8e-12 (F32 input), with maximum absolute differences 9.2e-5 and 1.3e-4. These are reduction-order differences, not a claim of bit-identical head outputs.

`GroupedOutputProjection` retains original FP8/E8M0 attention output weights and runs each independent group directly. It replaces the official conversion's persistent BF16 expansion. For the released layer-0 projection, 24,573 of 24,576 BF16 outputs match a strict BF16-weight/F32-accumulator grouped-einsum oracle exactly; the other three differ by at most 0.00390625 (one BF16 step on the tested values). NMSE is 3.31e-10. Actual weight scale codes 114–117 make the oracle's BF16 expansion exact. Native storage uses 33,587,200 payload bytes. Evidence: `records/native-dense-adapters.json`.

`python/ds41_model.py` now assembles the released 40-layer text target. A scoped constructor adapter leaves large weights on meta while initializing real runtime buffers; routed experts are represented by the cache rather than 15,360 placeholder weight modules. Dense admission is explicit, native bytes load through the validated reader, Engram tables become disk modules, and every reachable parameter/buffer is checked for unresolved meta storage. The original target attention sequence uses the native grouped adapter; original gates, shared-expert math and hyperconnections retain their reference behavior. This first stage deliberately disables vision, MTP/draft execution and target-layer feature collection. It is one KV context on its owning stream, with serialized host calls—not concurrent serving.

The target loads 1,214 dense tensors totaling 9,846,687,168 native payload bytes. A raw completion smoke for `The capital of France is` produces token IDs `[11111, 16, 1]`, decoded as ` Paris.` followed by EOS. The run uses an intentionally small 8 GiB routed-expert GPU cache: its first five-token prefill loaded 760 distinct experts and evicted 304. Subsequent steps still perform many expert loads. Raw elapsed times are retained for debugging, but this eager, IO-heavy correctness smoke is not a useful hardware throughput benchmark or the best runtime configuration. It must not replace the qualified baseline or be presented as good TPS.

The target provides context reset, position checks, failed-request reset requirements and unload. Runtime state is captured before binding native weight buffers, avoiding an accidental model-size clone. A reset/replay test reproduces all prompt logits exactly, rejects discontinuous positions and use after close, and releases 18,502,849,024 active PyTorch tensor bytes on close in the isolated test (dense weights plus cached experts/state). Helpers' KV references and rotary/index caches are cleared as part of unload. Evidence: `records/native-target-smoke.log`, `records/native-target-state.json`.

The installed Transformers tokenizer emits a model-type configuration warning. Tokenization is local, the configured compressed vocabulary validates, and execution uses the explicit official model implementation rather than Transformers AutoModel; this warning did not prevent generation and currently requires no root package change. It is recorded verbatim in the smoke stderr.

These results establish the first complete main-target execution path, not completion of the adaptive plan. Full teacher/quality screens and longer-context correctness, properly compiled execution, realistic cache configurations, MTP, live mixed tiers, server-owned quantization, Linux pressure control, multiple request contexts and HTTP API integration remain required. The working Lucebox baseline remains unchanged.


### Inductor qualification and warm decode profile

The native operators now have torch.library CUDA implementations and FakeTensor
shape contracts (`ds41_torch_ops.py`). `ds41_compiled.py` provides stateless,
fullgraph Inductor regions; weight buffers are inputs, not captured constants.
Compilation errors propagate. CPU IO and cache scheduling remain outside graphs;
CUDA graph capture is disabled. `TargetRuntime.set_compiled_math(True)` enables
only the qualified expert and RMS regions after resetting the context.

The released-target short screen preserves all logits exactly for three output
steps (`Paris.` and EOS), with zero timed expert loads for both configurations.
Eager decode was 1.635 TPS and compiled decode 1.621 TPS: compilation alone has
not improved throughput. These short warm-cache measurements are diagnostic,
not sustained performance acceptance. Evidence: `records/compiled-target-safe.json`.

Experimental HC fusion reduces the small component from roughly 1.1 ms to
0.07 ms and three kernels. It is explicitly gated behind `experimental_hc`,
excluded from the default compiled regions, and NOT accepted for inference:
whole-target logits drift substantially (NMSE about 0.34–0.45 in the HC-only
screen), and the third output changes from EOS. Local actual-model HC checks
show only a few differing BF16 elements, but this does not establish whole-model
fidelity or explain the amplification. Preserve the failed diagnostic alongside
the component speedups; component allclose is insufficient acceptance evidence.
See `compiled-regions-diagnostic.log`, `compiled-hc-actual.json`, and the four
`compiled-math*.json` strategy experiments in `records/`.

A separate eager warm decode profile has zero expert loads, 27,209 GPU events,
547.1 ms summed kernel duration and a 726.4 ms GPU span. Native FP8 matvecs take
198.4 ms and FP4 matvecs 161.0 ms; one stock F32 SGEMM family takes 104.8 ms.
The next performance priority is efficient native matrix execution, alongside
reducing fragmented reference operations. The profiler records actual N/K and
row counts, native payload bytes, and per-shape GPU time. Logical weight bytes
are not measured DRAM traffic. Profiling timing is not a TPS benchmark.
Evidence: `records/target-decode-profile.json` and the Perfetto-compatible
`records/target-decode-trace.json.gz`.

MTP, real lower-precision codecs/kernels, adaptive idle quantization, aggregate
pressure control, independent request contexts, HTTP integration and useful
end-to-end throughput remain unfinished. No completion notification is warranted.


### Rejected independent-group matrix parallelization

An explicit experimental `ds41_linear_grouped` ABI parallelizes four independent
32-value groups per output row, then uses the reference ascending-group FMA
order. It retains native packed weights and scale layouts. It is not selected
by NativeOps or any runtime default. It supports K up to 8192 and uses bounded
shared scratch; unsupported dimensions fail admission.

`tests/check_grouped_matvec.py` compares exact BF16 outputs on random native
FP4/FP8 weights with varying scales, realistic profiled shapes and non-aligned
output tails, for one and seven input rows. All 14 cases pass bitwise. Matched
allocation-free C-ABI timing shows realistic shapes slower: reference/candidate
speed ratios 0.59–0.88. Tiny fixtures are near parity and do not justify runtime
selection. Keep this as a rejected component experiment, not a model speedup.
The result rules out this particular four-warp/shared-partials design; it does
not rule out better parallel matrix kernels. Evidence: `records/grouped-matvec.json`.
The test runs in seconds and avoids a full-model load.


### Independent request contexts on the shared target

`ContextBank` owns each request's mutable window KV, compressed KV/index,
compressor partial-group state and Engram token history. Weight buffers and
rotary/hash constants remain shared. Activation rebinds module buffers without
copying the cache; outgoing CUDA buffers are recorded on the owning stream
before their lifetime can end. Source-layer scratch aliases are discarded and
rebuilt by the next forward. Position/failure metadata follows the context.
Create, activate, reset and release are serialized by the runtime call lock.

A separate context payload budget admits complete allocations before publishing
handles; exhaustion rejects a new context. The default context cannot be
released, and active contexts must be switched out before release. This budget
counts resident request buffers only: immutable reset templates, allocator
reservation, dense/expert payloads and workspace still need aggregate admission.
Changing math execution requires every retained context to be reset.

The real released-target check interleaves France/Japan prompts for two output
steps and compares against isolated executions: all 517,120 logit values and
selected tokens match exactly. At max_context=64 each context is 5,472,768 payload
bytes. Both additional contexts release, leaving the default context at position
zero. CPU tests cover isolation, unchanged weight ownership, budget rejection,
reset, active/default release rejection and capacity reuse. Evidence:
`records/target-contexts.json`, `tests/check_contexts.py`, and
`tests/check_target_contexts.py`.

This enables independent request state with one shared model/cache, not GPU
batching or HTTP serving. Long-context/ring-wrap interleaving, failure and
cancellation integration, scheduler fairness/backpressure and aggregate pressure
control remain to be qualified. Native MTP and adaptive mixed tiers remain
unfinished; the overall goal is still active.


### Owning-thread serving scheduler and native backend

`ds41_scheduler.py` adds a bounded round-robin worker with a single model-owning
thread. The backend factory and all begin/step/release/close calls execute there,
matching the runtime's CUDA stream ownership. Accepted-request capacity bounds
queued plus executing work; a separate active limit bounds resident contexts.
Every request has a bounded token queue. Full output queues suspend that request
without blocking other streams; a timeout retires slow consumers. Terminal state
is published separately so a full token queue cannot prevent cancellation/error
completion. Admission capacity is returned before terminal completion is visible.

Cancellation removes queued work without model admission or stops an executing
request after its current non-preemptible GPU step, then releases context state.
Shutdown cancels pending/active requests and drains the worker. Per-request errors
retire only their own context; startup/fatal worker failures finish pending work.
One initial prefill is still a non-preemptible scheduling unit, so this does not
provide prefill latency isolation or efficient GPU batching.

`ds41_serving_backend.py` supplies greedy native target execution and context
admission before generation. Prompt plus output allowance must fit the configured
context. Sampling, stop-string handling and chat-template adaptation are not yet
implemented in this backend; no HTTP/API compatibility claim follows from it.

Five deterministic CPU tests cover fairness, owner-thread execution, capacity
rejection/reuse, queued cancellation, slow-consumer isolation, request errors,
shutdown cleanup and startup failure. They now form the sixth CTest group; all
six pass. The real checkpoint test queues two requests during load, compares two
tokens each against direct execution (France `[11111,16]`, Japan `[30228,16]`),
and cancels a further active request. Tokens match; both normal requests finish
with length and the cancelled request releases its context before completion,
leaving only the default context. Evidence: `records/serving-scheduler.json`.
HTTP transport, sampling and templates, long-prefill fairness, native MTP,
adaptive mixed tiers and useful TPS remain required.


### First manual HTTP text server and standard-client qualification

`ds41_http.py` now connects the scheduler to the installed Starlette/Uvicorn
transport. It implements `/v1/completions`, `/v1/chat/completions`, `/v1/models`,
`/health`, `/ready` and JSON `/metrics`. Lucebox's existing large C++ server was
reviewed as a reuse candidate; importing its backend/global-state ownership into
the Python host would couple the wrong execution core. Reuse the existing ASGI
transport and the official checkpoint's standalone `encoding.py` instead.
`TextCodec` selects the official non-thinking chat format, validates context
before streaming headers, and preserves cumulative byte-level decoding. SSE
holds incomplete trailing UTF-8 until it becomes decodable, emits finish/usage
chunks and `[DONE]`, and cancels the scheduler request on transport failure.
Non-streaming disconnection also cancels the request. Queues remain bounded.

The initial API deliberately supports only greedy (`temperature=0`, `top_p=1`,
`n=1`) text generation, plain prompts or text system/user/assistant messages,
JSON/SSE responses and usage. Unknown options, sampling, stop strings, tools,
reasoning options, images, token-ID prompts and multiple choices are rejected.
This is partial OpenAI compatibility, not full serving-plan completion. Generic
API errors have JSON envelopes; runtime errors after SSE headers are SSE errors.
The transport has a 1 MiB body limit and bounded concurrent connections; scheduler
capacity, active contexts and per-request output queues have independent limits.
Metrics currently cover scheduler admission/completion, not all GPU/cache/IO or
pressure diagnostics required by the full plan.

Manual launcher: `scripts/serve.sh` (foreground, localhost:8041, one worker).
It acquires the lab GPU lock and owns the model only in the scheduler thread.
Ctrl-C drains the server and closes the runtime. Default context is 2048, expert
payload budget 32 GiB and request-buffer budget 256 MiB; all are explicit CLI
options. No service/startup hook is installed. Existing private Python packages
satisfy the pinned transport/client versions in `requirements/serving.txt`;
no root installation was needed.

Seven fake-backend HTTP tests pass: JSON/chat, SSE usage/finish, split UTF-8,
validation/body limits, queue saturation, transport-failure cancellation and
runtime errors. Six core CTest groups still pass. The live local server also
passes the standard OpenAI SDK test: JSON ` Paris.`, SSE ` Tokyo.`, official-chat
`OK`, simultaneous France/Japan completions, and a closed stream whose request
retires (metrics admitted=0 and cancelled=1). The smoke server was then stopped
with verified-process SIGINT and exited successfully. Evidence:
`records/http-live.json`, `records/http-server-smoke.log`, and
`tests/check_http_live.py`. These are protocol/resource checks, not model quality
or performance benchmarks. MTP, adaptive mixed tiers/quantization, aggregate
pressure control, broader API semantics and good prefill/decode TPS remain open.


### Pressure-aware expert budget and serving admission

`ds41_pressure.py` separates Linux telemetry from a deterministic budget policy.
It periodically reads MemAvailable and memory/IO PSI, and checks memory.max and
memory.high headroom through the current cgroup's ancestors. Missing optional
PSI/cgroup files are tolerated; mandatory telemetry failure pauses admission
rather than inventing headroom. It does not create cgroups, write kernel
settings or require root. The current path assumes the usual unified cgroup-v2
mount at `/sys/fs/cgroup`; unusual mount/namespace layouts need explicit probe
configuration and qualification.

The cache target adds current resident/reserved expert payload back to observed
spare memory, avoiding self-induced free-memory oscillation. It respects system,
cgroup and GPU/allocator headroom plus upcoming request-state/workspace allowance.
Pressure shrinks quickly, stops new-request admission and prefetch, and reduces
CPU expert staging. Recovery holds for 30 seconds and then grows at up to
1 GiB/s. IO pressure alone pauses background prefetch. Defaults reserve 8 GiB
system headroom, 2 GiB device headroom and 2 GiB upcoming workspace; these are
conservative policy parameters, not measured per-shape workspace guarantees.

`MemoryController` runs on the scheduler owner between model steps and before
new context admission. It calls actual pool budget/collection/allocator release,
retains leases and pending GPU users, and exposes samples, decisions, payload,
CPU cache and PyTorch allocation counters under HTTP JSON `/metrics.backend`.
Exact demand loads remain enabled when prefetch is paused. Pressure admission
errors return HTTP 503 for non-streaming requests or a streaming error after
headers. This changes residency, not expert precision or routing.

Injected pressure with three actual experts keeps two pinned, evicts the third,
and releases 18,800,640 active tensor bytes plus 20,971,520 allocator-reserved
bytes. It reports the remaining over-budget pinned bytes until leases retire,
then reaches the one-expert target. Pinned execution and a subsequent exact
demand miss work with prefetch disabled. Missing-telemetry injection pauses
admission and is visible as an error. This proves allocator release in the
component, not a machine-wide MemAvailable change under external load.
Evidence: `records/memory-controller.json`.

The full serving scheduler still matches both direct-reference token sequences
and cancels/reclaims its extra context with the default controller enabled.
Its live sample records quiet memory/IO PSI, the unchanged 32 GiB configured cap,
and no outstanding expert events. Evidence:
`records/serving-scheduler-pressure.json`. Six deterministic pressure-policy
checks, six scheduler checks and the other five core groups pass through seven
CTest groups; eight HTTP checks also pass, including 503 admission propagation.

Limitations remain explicit: polling occurs between non-preemptible steps, so a
long initial prefill delays response. No delegated-cgroup stress/PSI poll-trigger
integration, model-bootstrap admission, exact workspace estimator, MTP lookahead
control or idle-quantizer cancellation is claimed yet. New representations and
maintenance jobs do not exist to reclaim or pause. Real mixed tiers, MTP,
quantization/quality work and good prefill/decode TPS are still unfinished.


### Real compact expert codec and GPU operator (not enabled for serving)

The runtime now reuses the existing local Lucebox ROCmFPx CPU quantizer, vendored
with its MIT notice and exact source hashes in `third_party/rocmfpx`. The C source
is unchanged; a portability shim removes the dependency on ggml execution.
`src/quantize_ffi.cpp` decodes original FP4/E8M0 weights one row per worker,
uses the existing two-codebook MIX fitter, and maps its second book's indices
into ROCMFP2S signed-half-scale layout. Source bytes are never rewritten and no
whole-matrix F32 copy is created. CPU workers are bounded to 1–32. Per-feature
nonnegative F32 importance weights are supported for subsequent calibration.

The explicit codec ID is `rocmfp2s-mix-search-v1`: 32 two-bit indices in eight
bytes plus two signed UE4M3 half-block scales, ten bytes total (2.5 bits/weight).
This is not official FP4 and is not literally a two-bit floating-point format.
The inherited fitter searches five nearby scale codes, not all scales. An
initial exhaustive-optimality assertion failed (MSE 10.5 versus 10.375 for one
half-block); inspection confirmed the bounded search. Tests now independently
verify the documented candidate-window algorithm, not a false global-optimum
claim. More exhaustive or activation-aware candidates remain future work.

`ExpertQuantizer` provides bounded CPU encoding/decoding. `NativeOps.fp2_linear`
and the HIP kernel execute the packed format directly, using the same native
block32 FP8 activation quantization and BF16 output interface. `Fp2ExpertModule`
preserves F32 clamp/SiLU/routing before BF16/down activation quantization. It is
an explicit standalone approximation component: native/exact mode, default
cache publication and HTTP serving do not select it. No fake low-tier aliases
or full-weight expansion are used.

Four CPU checks cover every valid UE4M3 scale and sign, invalid scales/source/
importance, parallel determinism and independent unweighted/weighted fitting
oracles. All eight CTest groups pass in release and ASan/UBSan builds. The prior
native FP4/FP8 batched/nondefault-stream fixture regression also passes. On GPU,
all 513 tested FP2S projection outputs exactly match independent dequantized
F32 multiplication rounded to BF16, including output tails and every scale/sign.

For real main layer-0 expert-0, payload shrinks from 18,800,640 to 11,059,200
bytes; encoding the three projections takes roughly 0.116/0.115/0.113 seconds
with 32 workers. A four-vector random-input complete-expert diagnostic yields
output NMSE 0.2200 and cosine 0.8835 versus native FP4. This is substantial local
approximation error and is not an acceptable model-quality result. Decode-shape
component time is 0.7109 ms for FP2S versus 0.6764 ms for native FP4: compactness
has not yet delivered a speedup in the reference kernels. Evidence:
`records/fp2-gpu.json`, with PASS limited to arithmetic/execution checks.

Server-owned async quantization, atomic sidecars, held-out input sampling,
quality-driven refinement, genuine mixed-tier publication and FP4 promotion
are still required before adaptive serving can use this representation. FP1,
MTP and useful full-model TPS are also unfinished. No completion notification
has been sent.


### Bounded quantization service and immutable sidecar restart cache

`ds41_artifacts.py` defines a non-executable raw-byte sidecar format with bounded
JSON metadata, source/catalog identity, canonical expert payload SHA256, codec
and calibration identity, validated projection shapes, per-part hashes and a
whole-record content hash. ROCMFP2S reserved scale codes and malformed/oversized
records are rejected. Data records are immutable and content-addressed. A record
is flushed/fsynced before atomic logical-reference replacement, so an interrupted
publication leaves the earlier reference usable. Older records support explicit
rollback reads; no in-place checkpoint or record mutation is used.

Writers serialize through an unprivileged file lock. A default 8 GiB disk quota
counts all retained/orphan records, and existing identical records do not charge
twice. Quota exhaustion rejects preparation without moving the current reference.
There is no automatic garbage collector yet: future version retirement must
identify safe rollback/active-record retention before deleting old records.
Five CPU tests cover roundtrip/restart, version retention, interrupted reference
replacement, checksum/provenance failures, size/shape/scale validation and quota.
All nine core CTest groups pass.

`ds41_quantization_service.py` owns one CPU quantization worker with up to 32
codec threads, bounded pending-job count and conservative working-memory charges.
Its separately bounded native source cache defaults to 64 MiB; job reservations
default to 192 MiB. These are separate component budgets, not a measured RSS cap.
Requests deduplicate by expert/codec/calibration. Importance vectors are copied
and detached from caller graphs before the job runs. Ticket cancellation affects
only that subscriber. Administrative pause cancels queued work and checks running
jobs between source/projection/publication units. Publication is serialized with
pause. Failed/cancelled jobs do not retain large tensor traceback frames. Results
are small descriptors rather than whole payloads retained by completed futures.

Every preparation starts from a verified canonical FP4 expert. Restart reuse
validates the sidecar against the freshly read canonical payload hash; it saves
quantization but still reads the native expert. An unchanged catalog identity
alone is not treated as a newly verified payload hash. Persistent artifacts do
not certify quality and are not automatically published into GPU execution.

The real-source test prepares main/0/0, checks its known canonical SHA, validates
11,059,200 payload bytes, deduplicates two subscribers, rejects excess work, and
proves one subscriber's cancellation does not abort the shared job. A fresh
service instance reuses the same immutable record. Pausing a second expert's job
at a projection boundary prevents partial publication and releases job charges.
The test uses a temporary cache directory on the workspace filesystem and cleans
it after validation. Generation was about 0.416 s and restart reuse about 0.083 s
in this diagnostic, not a serving or disk-bandwidth benchmark. Evidence:
`records/quantization-service.json` and `tests/check_quantization_service.py`.

The service is ready for runtime integration, but default HTTP serving remains
native-only. Automatic adaptive preparation, governor pause/budget linkage,
quality-gated live FP2/FP4 version selection/promotion and sidecar garbage
collection remain required. Held-out sampling/refinement, FP1, native MTP and
good end-to-end TPS are also still unfinished. No completion notification is due.


### Live compact/native versions and transaction precision views

`GpuExpertPool.acquire_version()` now supports immutable FP2S sidecar versions
alongside native FP4 in the same payload/reservation/LRU budget. Default
`acquire()` remains native. A compact load validates catalog identity, canonical
expert payload SHA (verified once per pool lifetime), sidecar integrity and all
projection dimensions before upload. Both tiers reuse the existing lease/event
retirement rules. Distinct revisions can coexist; no live allocation is
rewritten or disguised as another format.

`PrecisionManifest` publishes compare-and-swap version changes with epochs.
`PrecisionSnapshot` defensively copies a read-only mapping and resolves missing
entries to native precision. Snapshots retain logical immutable record identities,
not every GPU allocation. An evicted old version can be reloaded while preserving
the snapshot's selected arithmetic. Sidecar GC must retain snapshot-reachable
records; no such GC currently deletes them.

`VersionTransitions` stages bounded jobs on one background stream/worker. The
old version remains pinned during preparation; both old and target footprints
must fit the shared budget. Load completion alone does not publish precision.
Owner-boundary `poll()` checks the expected prior version, publishes an accepted
transition, and releases staging leases. Cancellation/stale/failure leave the
manifest unchanged. The pressure controller pauses/cancels transitions before
trimming and resumes staging after recovery. Publication still requires explicit
caller/policy approval; this component does not establish quantization quality.

The real expert test proves FP2 execution remains exact to its own reference
while FP4 loading is blocked, with 11,059,200 resident FP2 bytes plus 18,800,640
reserved FP4 bytes. Insufficient transition space fails without changing precision.
FP4 appears only after polling; frozen FP2 snapshots survive physical eviction
and reproduce their old outputs after reload. Cancelling a ready target does not
publish it. Final reclaim releases 29,859,840 active bytes. Evidence:
`records/live-expert-versions.json`. The original native pending-event/eviction
regression also passes (`gpu-expert-pool-versioned.json`), as does pressure
reclamation with the transition-pause hook (`memory-controller-versioned.json`).

`TargetRuntime` now binds one precision view across every routed expert in a
forward. It accepts an explicit `precision_snapshot` for a longer transaction;
otherwise it polls ready transitions at the forward boundary and captures the
current manifest. Supplying a snapshot suppresses that automatic publication.
Optional `sidecars` enable transition staging; default HTTP construction still
selects only native precision. Attention/KV and the BF16 hidden-state interface
remain unchanged by expert tiers. Compact demand reload works; compact miss
prefetch is not implemented yet.

A released-target test actually substitutes routed expert main/0/32. Its first
token remains Paris, but raw full-logit NMSE is 0.5463 for this explicit one-expert
approximation. This is substantial logit drift; raw NMSE alone is not a
translation-invariant distribution or task-quality metric. It must not be taken
as a passed quality screen. Replaying the frozen native snapshot and subsequently
promoting back to FP4 both reproduce every native reference logit exactly.
Evidence: `records/target-live-versions.json`. Ten CTest groups and eight HTTP
protocol tests pass. These establish mechanics and replay, not speed or quality.

Automatic usage/error-based tier selection, held-out calibration and quality
gates, sampling/refinement, sidecar retirement/GC, complete aggregate pressure
admission, native MTP/KV rollback and good prefill/decode TPS remain required.
The adaptive goal remains active and no completion notification is due.


### Distribution-aware precision diagnosis and actual layer propagation

`ds41_quality.py` now reports centered-logit NMSE, top-k overlap, top-one
agreement, KL(reference || candidate), total variation and probability of the
reference winner alongside raw tensor error. This avoids mistaking softmax-
invariant constant shifts for distribution changes. CPU analytical checks verify
constant-shift invariance (within F64 rounding), swapped winners, extreme finite
logits and invalid inputs. These metrics are diagnostics, not task-quality or
statistical acceptance gates.

`tools/diagnose_precision_drift.py` loads the released target once, captures
bounded CPU layer/routing traces for the same teacher-forced prompt, compares
one compact expert on its actual native input/routing weight, and replays the
frozen native view. Captures are bounded to a 64-token diagnostic prompt; it is
not a default online sample collector. It does not report instrumented timing
as a throughput benchmark. The ordinary mixed-version check now also records
distribution metrics whenever rerun.

For `The capital of France is`, changed expert main/0/32 sees one actual vector
with routing weight 0.4217. Its complete-expert output NMSE is 0.10766 and cosine
0.95041 versus native FP4 (less error than the earlier random-input screen, but
still significant). Full-logit centered NMSE is 0.3980, KL is 0.14059 and total
variation is 0.20598. Paris remains top-one, with probability falling from
0.59188 to 0.45069; 17 of the top 20 IDs overlap. This is genuine distribution
drift on one prompt, not just a common logit offset or a passed quality screen.

The altered expert affects an earlier prompt position: layer-0 aggregate hidden
NMSE is 8.3e-5 while its last-token hidden state is still exact. At layer 1 the
last-token hidden NMSE is 8.34e-4. Routing sets first diverge at layer 4 (one
prompt position), where last-token NMSE reaches 0.0342; later attention/routing
propagates the perturbation. Every layer in a subsequent native replay matches
its original native tensor exactly. This supports error propagation through
the model rather than stale-cache contamination in this particular test; it
does not prove absence of every runtime defect or equivalence to an external
official teacher. Evidence: `records/precision-drift.json`.

Consequently the initial FP2S encoding remains ineligible for automatic demotion.
Actual-input sampling, held-out calibration/refinement and broader distribution/
task-quality screens are needed before assigning a quality threshold. The
observation also reinforces why locally close compiled arithmetic needs whole-
model validation. Automatic adaptive policy, native MTP and good prefill/decode
throughput remain unfinished; the goal is still active.


### Bounded actual-input reservoir and optional serving collection

`SampleBank` retains BF16 input bytes, routing weight, expert identity, opaque
request hash, token position, prefill/decode phase, precision epoch and capture
age. It uses a global byte/metadata charge and per-expert/per-split limits rather
than allocating a reservoir for all 15,360 experts. Random priorities replace
lower-priority samples. The default library budget is 256 MiB, with 32 rows per
expert/split. Conservative accounting includes 1,024 metadata bytes per vector;
this is not a hard RSS limit. A serialized producer can temporarily hold a small
extra row and conversion scratch. Consumers must account for sample snapshots
they retain outside the bank.

Request hashes determine training versus validation membership (80/20). Context
creation gets an opaque UUID, context switches preserve it, and reset creates a
new request identity. Exact input-byte duplicates for the same expert are rejected
across retained splits, including repeated prefixes in different requests. This
prevents duplicate retained examples from masquerading as held-out observations;
it is not a guarantee against semantic overlap or duplicates after eviction or
clearing. No raw prompt text/token IDs are stored by this reservoir.

`CachedMoE` reuses the existing CPU routing-ID read to map expert rows to token
positions. Optional capture happens after successful expert submission and
stores detached CPU bytes, not GPU tensor references or autograd graphs. A
random-phase stride preselects batch rows at marginal rate 1/N before per-row
priority admission/copy, avoiding a Python hash and GPU copy for every input
vector. This systematic batch sampling is not independent Bernoulli sampling;
validation must account for request grouping/correlation. At N=1024, a 100,000-row
batch preselects at most 98 rows. A CPU adapter check verifies decoded samples
match their recorded source positions, and at most 98 copies occur (32 retained).

Capture is off in the launcher by default. `--sample-mib 256 --sample-every 1024`
enables it on the shared model for all request contexts. The pressure controller
pauses capture, clears bank-owned data on memory pressure/missing telemetry, and
reports counts/charges under `/metrics.backend.samples`. IO pressure pauses
without clearing. Pressure and manual pause reasons are independent for both
sampling and version staging, so recovery does not undo an operator's pause.
The controller still runs between non-preemptible model steps.

A real-target dense-capture screen uses two prompts and a 16 MiB bank. From 2,400
routed-row observations it retains 1,489 vectors across 826 experts: 1,049 training
and 440 validation rows, charged at 16,772,096 bytes. It rejects 684 duplicate
inputs and reports no capture errors. Retained request sets and cross-split input
bytes are disjoint per expert. Turning collection off and replaying both prompts
reproduces every logit exactly (Paris/Tokyo first tokens). Clearing removes all
bank-owned charges; no claim of immediate OS RSS release is made. Evidence:
`records/target-samples.json`. This deliberately dense screen does not measure
normal-rate overhead or establish sufficient coverage for any quantizer.

Seven reservoir CPU tests, two CPU tensor-capture checks and context identity
checks pass. All eleven core CTest groups and eight HTTP checks pass. Real
pressure reclamation clears the sample bank (`memory-controller-samples.json`),
and live version staging/eviction continues to pass with independent pause
reasons (`live-expert-versions-sampling.json`).

The next calibration layer must use genuinely separate request/input sets,
minimum coverage, canonical reference outputs and held-out acceptance before
publishing revised quantization. None of that is implied by collected vectors.
Automatic quality-gated tier policy, calibration/refinement workers, FP1, native
MTP and good prefill/decode performance remain unfinished. No completion notice
has been sent.


### Owner-stepped held-out calibration and real-input audit

`ExpertCalibration` snapshots bounded training/validation inputs, checks coverage,
request/input separation, age and shape, then executes at most one small GPU
chunk per caller step. It collects native FP8-quantized input second moments
(weighted by routing squared) and native down-projection input moments. Only
training rows determine those statistics. `QuantizationService` asynchronously
fits the candidate from canonical source weights. The GPU is not pinned waiting
for CPU fitting. Complete native, baseline and candidate FFN outputs on held-out
rows are scored separately over older/recent cohorts. Job snapshots/work arrays
have conservative separate charges (16 MiB default); GPU weight allocations stay
inside the shared pool budget. Cancellation releases the job snapshot.

`CalibrationLimits` defaults to eight rows per split, two requests per split,
24-hour sample age, maximum local NMSE 0.05, at least 2% relative improvement and
no cohort regression beyond 2%. These are configurable conservative local rules,
not empirically established task-quality guarantees. Even `local_candidate`
does not authorize serving publication: reports include source/version identities,
sample signatures, hardware/library fingerprint and `publication_authorized=false`.
Automatic idle scheduling, durable report policy and global quality acceptance
remain to be connected.

Native expert hidden-feature extraction shares the original clamp/SiLU/routing
math and records GPU lifetime events through its lease. It refuses compiled
feature extraction rather than silently changing execution arithmetic. Native
execution still matches the independent complete-expert fixtures and in-flight
retirement checks (`gpu-expert-pool-calibration.json`). Twelve CTest groups pass.

The synthetic disjoint-input real-expert pipeline passes all mechanics checks:
insufficient coverage skips work; feature extraction reconstructs native output
exactly; eight bounded GPU chunks plus CPU fitting complete the audit; cancellation
releases the job. The candidate improves held-out NMSE from 0.20671 to 0.19911,
but is correctly rejected by the absolute-error rule. Evidence:
`records/expert-calibration.json`.

An actual-input audit collects eight public prompts (96 input tokens) under native
precision, choosing an expert by sample coverage rather than validation error.
Expert main/34/131 has 32 training and 32 held-out vectors from four distinct
requests in each split. Calibration reduces held-out NMSE from 0.21914 to 0.21105
(about 3.7%); both older and recent cohorts improve, but absolute error remains
far above the configured limit. The decision is `reject_absolute_error` and the
serving precision epoch stays zero. Dense instrumented collection takes about
77.8 seconds; calibration itself about 0.69 seconds in this diagnostic. Neither
is presented as a throughput benchmark. Evidence:
`records/actual-input-calibration.json` and `tools/calibrate_actual_inputs.py`.

This validates held-out feedback and measured modest improvement, not adequate
FP2 quality. Better representations/fitting or native streaming remain necessary.
Automatic adaptive selection/publication, idle orchestration, FP1, native MTP
and good prefill/decode TPS remain unfinished; no completion notice is due.


### Exact register-tiled FP8 option and measured target improvement

A bounded component study tests 2/4/8/16-group register tiles while preserving
one warp per output row, the original 32-value reduction tree and ascending-group
FMA order. It introduces no LDS partial-reduction buffer or extra warps per row.
All 70 synthetic format/shape/row cases across five candidates preserve every
output bit in the screen (including tails). Four-group FP8 is the useful candidate:
realistic matrix screens show roughly 18–33% speedup, with run-to-run variation.
FP4 gate/up decode regresses and larger tiles do not help enough. A direct E2M1
bit-decoder alternative also fails to improve FP4; it stays experimental. No
unconditional FP4 dispatch change is made. Records: `tiled*-matvec.json`.

`NativeOps` now offers `reference` and `fp8_tiled`. The latter changes only FP8
linears with K<=8192; FP4, FP2S, BF16 and unsupported-width paths retain their
existing implementations. Source packed bytes/scales and activation/output
precisions are unchanged. Runtime changes require every context to be reset,
no pinned/in-flight expert versions and compiled regions disabled. Current
compiled custom operators retain their reference dispatch, so combining them
with this mode is explicitly rejected rather than silently benchmarked as tiled.
The manual launcher exposes `--native-linear-kernel fp8_tiled`; default remains
`reference`. Native fixture/nondefault-stream checks pass with the option.

The complete target loads once for a matched warm A/B/B/A test using a 64 GiB
expert cap and the counting prompt (10 input tokens, eight output tokens per run).
All four timed runs have zero expert loads and every tested logit is bit-exact
between modes. Reference prefill is 2.7605 TPS versus 2.9849 TPS tiled (1.0813x);
strict decode is 1.6193 versus 1.7085 TPS (1.0551x), excluding first-output prefill.
The decoded prefix is ` 1, 2, 3`. Evidence: `records/target-fp8-tiled.json`.
This is a short eager/reference-host screen at tiny context, not sustained or
long-context performance and emphatically not good throughput yet. The historical
uniform-FP2 Lucebox baseline remains much faster with different precision/math.

The tile study is finished; these modest gains do not justify an extended tile-
size search. Larger matrix/MoE/attention work and native MTP are still needed.
Automatic adaptive policy/idle scheduling and broader quality evaluation also
remain incomplete. Twelve core CTest groups pass; no completion notice is due.


### Request transactions and verified rollback groundwork for native MTP

`ContextBank` now saves/restores active request buffers with opaque bank-owned
handles. Snapshot clones count against the same payload budget as live contexts,
with an independent checkpoint-count limit (32 default). Admission precedes
allocation; publication follows complete cloning. Saved position, failure flag,
request generation and last precision epoch restore together. Reset/release
invalidate associated handles. A handle from another bank/context or an older
request generation is rejected. This payload accounting still excludes immutable
reset templates, Python metadata and unrelated model/workspace allocation.

`TargetRuntime.begin_transaction()` captures one immutable precision view.
`forward()` automatically uses that view while the context's transaction is open;
explicit mismatched transaction/snapshot arguments are rejected. Rollback restores
KV, compressed/index cache, compressor partial-group buffers and Engram token
history, then clears per-forward shared attention aliases. Commit releases the
checkpoint. An injected failed operation can be rolled back; failed work cannot
be committed. Context switching preserves separate transaction metadata. Operator/
compiled-mode changes are blocked while any saved request state exists. Request
state counts/charges are available in memory-controller metrics.

Provisional forwards suppress input sampling so rejected speculative vectors do
not enter calibration. Physical cache loads/hits/IO remain counted as actual work.
There is no deferred accepted-sample flush yet: future MTP orchestration must
replay/commit accepted observations deliberately, rather than claiming complete
sampling integration. Greedy target state is covered; RNG/sampling correction,
draft feature ownership and complete MTP rollback still require integration.

Three CPU checkpoint tests pass for every supplied mutable buffer, metadata,
unchanged live pointers, shared admission, checkpoint limits, foreign handles,
context isolation and reset/release invalidation. The released-target test starts
at a five-token prefix (an incomplete ratio-2 compressor group), explores a wrong
branch, injects a partial buffer mutation/failure, restores, and reproduces three
reference logit vectors exactly. Commit releases 5,472,768 active GPU bytes;
provisional sampling is unchanged and normal collection resumes afterward.
Evidence: `records/target-transactions.json`.

Small original-Transformer tests separately cross the eight-position attention
ring boundary and partial compressor groups for ratios 0/1/2. Each wrong-branch
rollback reproduces three teacher-forced output vectors exactly. These use tiny
random weights rather than loading a full model. Evidence:
`records/transaction-small-r0.json`, `-r1.json`, `-r2.json`. Twelve core CTest groups
and eight HTTP protocol checks remain passing. The real-target test is short
context; these checks do not establish long-context MTP acceptance or TPS.

Source inspection confirms this checkpoint uses three DSpark stages, a trained
block size of five, noise token 128799, target features from layers 37/38/39 and
Markov rank 256. Its forward_spec interface is block drafting with a Markov bias
and confidence head, not simply an ordinary autoregressive draft. These details
must guide native loading/verification. Native MTP weights and draft execution
are NOT loaded yet. Automatic adaptive orchestration, broader quality evaluation,
remaining serving semantics and good throughput also remain unfinished.

## Native resident DSpark draft execution

The optional `TargetRuntime(..., mtp=True)` loads the released three-stage DSpark
model without changing the checkpoint's BF16/FP8/FP4 storage, trained five-position
block or target feature layers 37/38/39. Main embeddings/head are shared. The 384
MTP routed experts occupy 7,219,445,760 bytes in a separate fixed resident pool;
the main expert budget remains independently adjustable. Main plus MTP native
dense payload is 10,560,114,504 bytes. This reservation must be included when
choosing production admission budgets; MTP is not enabled by the HTTP launcher.

`seed_draft` appends accepted target features to each draft attention window;
`draft` returns the known next token plus five proposals, logits and confidence
without advancing target KV. Request snapshots now include draft window state
and its seeded position. Reset, rollback and request isolation use the same
ContextBank ownership as target execution. Compiled-math mode is rejected with
MTP until that combination is qualified.

The first released-model execution exposed CPU-created DSpark indices in the
reference helper, whose usual default-device assumption does not apply to this
host. The adapter explicitly transfers those indices to the query device.
`records/native-draft.json` records a passing full draft with native weights,
finite outputs and bit-identical rollback/replay for every ID/logit/confidence.
The five proposals after the known Paris token form `. The capital is `.
Loading took 10.84 seconds and the first draft 0.169 seconds in this short case;
these are not accepted-output TPS measurements. No MTP expert loads occurred
while drafting/replaying. The CPU snapshot checks also verify draft-position
restoration.

`records/draft-attention.json` independently compares the adapter flow against
DeepSeek's DSparkAttention using small random BF16 projections: 12 draft calls
with prefix lengths 3/8/11/19, including window wrap, have exact outputs and KV
buffers. That isolates seeding, positions, rotary application and attention
flow; native grouped projection qualification remains the separate existing
operator checks, and this does not certify full-model quality.

Still required: target verification and accepted-token scheduling, EOS/output
budget correctness, accepted-feature updates after rejection, HTTP integration,
and measured acceptance/throughput. Draft execution alone does not demonstrate
speculative speedup or complete the adaptive runtime.

## Greedy speculative verification oracle

`ds41_speculation.verify_greedy` consumes the already-emitted known target token
and checks up to five DSpark proposals. A mismatch returns the target correction
and ends that block; rejected proposal IDs never enter target KV. The final
returned token remains unconsumed for the next call. Output budget and EOS bound
the work. One request transaction freezes target expert versions throughout the
block, suppresses provisional calibration sampling and restores main/draft state
if an exception interrupts verification. Accepted-feature seeding advances the
draft window alongside the target.

This first implementation deliberately executes target positions sequentially
as a correctness oracle for the future batched verifier. It cannot provide a
speculative decoding speedup and is not selected by the HTTP serving backend.
Accepted-input calibration capture during speculative execution remains pending;
provisional vectors are not admitted into the reservoir.

Released-model checks (`records/greedy-speculation.json`) compare all-matched,
first-mismatch, later-mismatch, truncated-output and EOS cases with an independent
ordinary greedy continuation. Every emitted token matches that continuation;
main/draft positions and snapshot release are checked. An injected exception
after draft KV mutation restores every request buffer and leaves the context
usable. Actual native proposals on this deliberately short France prompt match
one continuation token (period), then target EOS replaces the draft continuation.
This single prompt is not a workload-level acceptance-rate estimate. The 12 core
test groups, 8 HTTP protocol tests and 3 CPU checkpoint tests also pass.

The next performance step is chunked target verification. The official nonzero-
position window/compressor/indexer paths assume one token, so merely passing a
five-token tensor is incorrect. A batched adapter must preserve each position's
window contents, partial compression-group state and shared per-layer index/
candidate state, produce logits at every verified position, and replay only the
accepted prefix after rejection. It must pass this sequential oracle before
reporting accepted-output throughput.

## Five-position target verification chunks and batched MTP acceptance

`TargetRuntime.forward(..., full_logits=True)` can return all position logits.
Nonzero-position verification chunks are bounded to five tokens and are rejected
with compiled-math mode until that combination is qualified. `NativeAttention`
batches large Q/K/V and output projections, but executes ring updates, compressed
KV pooling, sparse selection and attention reads in causal position order. Each
position owns separate transient cross-layer shared index/candidate state. This
prevents later positions from replacing a source's indices before downstream
consumer layers use them. Chunk-local bridge state unwinds on success or error.

The first released-model comparison failed despite exact small random tests:
logit NMSE was 0.0453, with this sample's argmax unchanged. Layer-level hooks
located the first tiny differences in hyperconnection F32 arithmetic; these
became significant after downstream quantization. BLAS may choose a different
accumulation order for five rows than for one. The chunk context now retains the
original per-position HC arithmetic instead of batching that sensitive region.
The failure and diagnosis remain in `records/target-chunk-first-diff.json` and
`records/target-chunk-diagnosis{,-hc}.json`. This is another example of why local
random tests or matching a few top tokens do not qualify a full-model change.

With that correction, `records/target-chunk.json` has bit-identical logits at all
five positions, target features and every mutable main/draft buffer compared
with sequential execution. Warm execution with a 64 GiB main-expert cap had zero
timed expert loads: 3.1399 seconds sequential versus 2.4640 seconds chunked,
about 21.5% less time. That is processed target positions, not accepted output
TPS. The measurement is a short prefix and one block, not a long-context gate.

The small original-model checks compare six prefix lengths (3/7/8/11/19/35),
compression ratios 0/1/2, and a separate two-level candidate/index-source case.
All tested position logits and attention cache bytes match exactly. Evidence:
`records/target-chunk-small-r{0,1,2}.json` and
`records/target-chunk-small-two-level.json`. Two CPU tests verify exception
cleanup and nested-entry rejection for the chunk-local bridge state.

`verify_batched_greedy` verifies up to five proposals under one frozen precision
transaction. On early rejection or EOS it restores the original main/draft
state, replays only the valid input prefix under that same snapshot and appends
only accepted target features to draft KV. A replay-decision mismatch is an
error, not silently accepted. The final correction/last output remains
unconsumed. `target_steps` includes discarded verification and replay work.
`records/batched-speculation.json` passes the same all-match, early/later-reject,
output-limit, EOS and injected-error cases as the sequential oracle, plus real
native proposals. This remains an optional runtime component; HTTP does not yet
select it, and speculative accepted-input calibration capture remains pending.

### Initial accepted-output MTP measurement

`records/native-speculation-benchmark.json` records a target/MTP/target/MTP/target
sequence on one official-template counting prompt: 24 input tokens and 16 output
tokens (15 timed continuation tokens after the prefill-produced first token).
All five runs emit identical IDs/text. With a 96 GiB main-expert cap, the final
warm MTP run has **1.9099 accepted tokens/s** and the adjacent target-only runs
have **1.6074 and 1.6055 tokens/s**, about **19% higher accepted throughput**.
Those final three decode measurements have zero expert loads. MTP timing includes
drafting, verification and any replay; this case accepts all 15 proposals in
three blocks, so it is a favorable acceptance case rather than a representative
workload result. The initial MTP run has 14 expert loads and 1.8707 tokens/s.

The initial target-only request is cold (613 expert loads, 0.7319 decode tokens/s)
and is not used as the speedup denominator. Warm prefill is 2.93–2.99 input
tokens/s. Prompt prefill and initial draft seeding are reported separately;
accepted decode excludes the prefill-produced first token from its numerator.
`records/native-speculation-first-benchmark.json` retains the earlier three-run
screen, which had unequal nonzero loads and therefore weaker comparison evidence.

This is useful evidence that native MTP can improve actual output throughput,
but **absolute performance remains poor** compared with the preserved different-
precision Lucebox baseline. No long-context/concurrent-stream speedup or broad
quality acceptance is established. Next work still includes faster native-format
projection kernels, broader acceptance/quality screens, serving integration,
accepted-input calibration collection and automatic adaptive/idle orchestration.

## Existing MXFP4 integer-dot strategy and original-precision alternatives

The optional experimental `mxfp4_q8` native-linear mode adapts the existing ggml
MXFP4/Q8 integer-dot strategy for this chip. Original official adjacent-nibble
FP4 expert weights and E8M0 scales are unchanged. The temporary activations use
per-32 signed Q8 values with F32 scales rather than the reference's FP8/E8M0
activations. Eight lanes cooperate per group; RDNA3's mixed signed dot4 intrinsic
computes four products per lane. This changes activation precision and reduction
order; it is not an exact native-FP8 execution path. Source hashes, the reused
instruction patterns and MIT attribution are recorded in
`third_party/ggml-mxfp4.json` and `third_party/licenses/ggml-MIT.txt`.

The mode is available for controlled TargetRuntime experiments only; default
execution and HTTP launcher choices remain unchanged. Kernel-mode changes still
require every context reset, no open checkpoints, and no compiled regions. Main
FP4 expert projections select the candidate explicitly; FP8 dense/attention and
the separately resident MTP pool retain their existing arithmetic.

`records/mxfp4-q8-component.json` passes a small independent integer-dot oracle,
zero inputs, multirow execution, the high-level bridge and invalid-input checks.
The scale oracle uses a separately rounded F64 quotient because Torch's F32
scalar division can multiply by a rounded reciprocal and differ by one ULP.
For realistic expert projection shapes, including Q8 preparation conservatively
in the candidate time while excluding reference FP8 preparation, initial
component speedups are roughly 2.2–2.9x. Synthetic output NMSE versus the FP8
reference is about 0.0007–0.0008. This is a component screen, not a model-quality
gate or a streaming-bandwidth measurement.

`records/target-q8-screen.json` compares two official-template prompts with five
teacher-forced logit vectors each. Reference replay and candidate replay are
independently exact within their own mode. All ten top tokens agree between
modes. The second candidate run and final reference run have zero expert loads:

| Prompt | Reference prefill TPS | Q8 prefill TPS | Reference decode TPS | Q8 decode TPS | Mean KL | Mean total variation |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Counting | 2.908 | 4.045 | 1.613 | 1.954 | 0.000304 | 0.000692 |
| Python function | 2.878 | 3.969 | 1.608 | 1.956 | 0.03274 | 0.04973 |

Warm gains are about 38–39% for this short prefill and 21–22% for decode. Centered
logit NMSE is 0.0246 / 0.00919 respectively. The code distribution change is
material despite matching top tokens. This screen is far too small to approve
quality, generalize throughput, or enable the candidate by default. A held-out
teacher/perplexity and task evaluation must precede such a decision. The source
checkpoint identity is included in the record.

Two alternatives keep the original FP8 activations. `subgroup_matvec` uses four
eight-lane groups per wave while reproducing the original width-32 reduction
tree and ascending-group FMA order. The synthetic screen is bit-exact, but gains
are mostly modest (about 1.0–1.3x for tested larger shapes), so it is not selected.
The `dot2` variant losslessly expands unscaled FP8/FP4 values into FP16 registers
and uses the existing ggml hardware dot2 instruction pattern. No persistent
weight expansion or source dtype change is involved. It is not uniformly exact
on this chip: the component numerical screen records sparse BF16 differences
with very small NMSE. Its measured gains are modest and the single-row expert
gate case regresses, so it is also not selected. Records:
`records/subgroup-matvec.json` and `records/dot2-matvec.json`. The dot2 screen uses
an explicit finite-output NMSE bound of 1e-7; the other variants still require
bit equality. No full-model quality claim is made for either alternative.

The original native FFI fixture regression still passes after the additions
(`records/native-ffi-after-q8.json`), and all 12 core CTest groups pass. Absolute
performance is still poor; neither a faster component nor ten matching top
tokens completes the adaptive-runtime or performance goal.

## Vendor dense and fixed-control components (integration in progress)

The isolated BF16 vendor-GEMM screen losslessly expands FP8/E8M0 operands into
BF16 compute tensors. It changes accumulation order, not stored checkpoint
values. At 32/128 rows the tested projections are about 21–281x faster than
reference batched GEMV; large single-row cases improve about 1.8–2.4x, while a
small single-row case regresses. Conversion/cache costs are excluded from those
component timings. The largest measured component reaches 20.49 logical
TFLOP/s (2*N*K*rows/time, BF16 operands); this is not model throughput or combined
GPU/NPU utilization. Evidence: `records/vendor-bf16-component.json`.

`DenseVendorCache` is a bounded derived-weight LRU with owning-thread/stream
checks, native fallback, admission pause, actual storage eviction and bounded
activation chunks. Canonical FP8 tensors stay in their original modules. The
GPU converter checks every expanded element for exact finite BF16
representability before publication, including rejection of underflow/overflow
and NaNs. It avoids per-32-row Python conversion loops and synchronizations.
Only one four-byte device validity flag is needed beyond the derived matrix.
The conversion fixture covers all finite FP8 codes, signed zero, partial tiles
and a nondefault stream (`records/fp8-expansion.json`). Small cache tests verify
rebuild equality, the cap, pressure release and fallback (`records/vendor-cache.json`).

Full-F32 projection and fixed per-row RMS/statistics operators preserve F32
operands instead of downcasting control arithmetic. Projection checks against a
float64 oracle have NMSE below 2e-13 and exact batch-versus-row replay. On the
24-by-20,480 HC shape the isolated F32 operator is about 6.7–8.4x faster than the
vendor F32 projection in this screen; tiny shapes regress. RMS checks cover
BF16/F32 inputs and weights at widths 96/1280/5120/20480, preserve output dtype
and match per-row replay exactly. Evidence: `records/f32-control.json` and
`records/row-rms.json`.

These components are not a full-model acceptance result. Vendor dense execution
remains off by default; integrated replay, speculative verification and quality
checks are required before selecting it for normal serving.

## Optional vendor-prefill integration: replay gate remains failed

The experimental controlled-math profile now connects fixed per-row native RMS,
full-F32 HC projections and a BF16-weight/F32-output router. The router uses a
fixed addition tree for selected-weight normalization. These operators remain
optional; the default target and HTTP launcher do not enable them. A bounded
FP8-to-BF16 derived dense cache can be active only during initial prefill,
returning to native operators for decode and draft execution. Pressure handling
clears derived storage and pauses admission; its real-cache test passes in
`records/memory-vendor-controller.json`.

With a 1 GiB derived-cache cap, the two short teacher-forced prompts measured
roughly 4.36–4.57 prefill TPS versus 2.87–2.92 for the warm controlled reference.
Decode remains about 1.7–1.8 TPS. These are small screens with differing expert
miss counts, not an accepted general performance result. All ten tested top
predictions match across modes, but repeated runs within each mode still change
logits. The strict replay assertion fails: `records/target-vendor-screen.json`.
This failure is preserved rather than relabeled as a pass. Broader quality and
causal isolation remain required before deployment.

The separate five-position causal-chunk check following vendor prefill passes:
all logits, hidden states and main/draft buffers match sequential execution
exactly. It measures 2.279 seconds for the chunk versus 2.849 sequential, with
zero timed expert loads (`records/target-chunk-vendor-prefill.json`). The dense
cache remains inactive throughout native draft/verification. These are processed
positions, not accepted-output speculative TPS. Earlier failing records are
retained to show the numerical issues fixed by the control operators.

Instrumented dense-operator replay did not find differing vendor outputs for
identical inputs (`records/vendor-operator-diagnosis.json`). It does not establish
the source of the remaining full-model variation. Next isolate attention and
other changed intermediate inputs with small captured cases before another
full-model acceptance run. The HTTP adapter's eight transport tests and the two
vendor math-scope cleanup tests pass after this integration; neither test set
qualifies model quality or integrated adaptive/MTP serving.

## Captured attention replay investigation

The synchronized reference/vendor/reference probe finds identical sparse-attention
inputs and outputs through calls 0–37. At calls 38–39, both Q and KV inputs have
already changed; sink and indices remain equal. Consequently this run does not
implicate sparse attention as the origin of replay variation. The first changed
case is saved locally without checkpoint weights and replayed independently:
both captured inputs produce exactly their recorded outputs on four repeats.
Evidence: `records/attention-replay-diagnosis.json` and
`records/attention-capture-replay.json`. Timings in the latter are diagnostic,
include first-use overhead and are not a warmed performance comparison.

The official sparse attention kernel is TileLang (not Triton), with 64-key
online softmax, BF16 probabilities and F32 accumulation. TileLang is installed,
but this kernel has not yet been compiled or qualified on the AMD device.
Next numerical isolation should inspect the layer preceding the changed Q/KV;
attention performance can be evaluated separately using this small saved case.

## Official attention compile attempt and fixed-control drift localization

The released TileLang kernel initially failed compilation because rocWMMA headers
were absent from its include path. Retrying with the existing checkout's
`library/include` through CPATH compiles, but the first launch fails with HIP
`invalid argument`; no valid output or timing was obtained. The launch failure's
cause has not been established. The original checkpoint is unchanged. The
reproducer is `tests/check_official_attention.py`; evidence is
`records/official-attention-{missing-header,probe}.stderr`. The empty JSON file
is not a successful benchmark. Do not select this backend from compile success.

A fresh fixed-control reference/vendor/reference layer-hook run still first
changes layer 36's gate weights despite an identical FFN-normalized input.
The router NMSE is 1.80e-13 and maximum absolute weight change 1.19e-6; downstream
FP4 rounding amplifies it. Shared-expert outputs remain exact at that layer.
This narrows the next isolation to the router projection/postprocessing with
actual layer-36 inputs, rather than attention or generic full-model tuning.
Evidence: `records/vendor-fixed-control-diagnosis.json`. A previously passing
layer-37 random/captured gate test does not cover this failing layer-36 case.

## Layer-36 router tie-order fix

The actual layer-36 capture reproduces routing-weight variation without loading
the full model. Native projection, temperature division, softplus, square root
and biased scores are exact across repeats, while ROCm `topk` permutes equal
scores. This changes selected-weight addition order even when the selected set
is unchanged. Records: `records/gate36-capture.json` and
`records/gate36-isolated-replay.json` (the latter deliberately fails its gate).

The experimental NativeGate now uses stable descending argsort, resolving exact
ties by ascending expert ID before normalization. The same real case now has
exact batch-versus-row projections, expert indices and routing weights, plus
exact routing-weight replay on eight repeats (`records/gate36-stable-routing.json`).
The diagnostic's separate raw-topk stage still demonstrates the original
nondeterminism. Stable tie selection defines behavior at a cutoff tie and is an
explicit numerical policy, not proof of bit parity with the released topk.
Default serving remains unchanged; full-model replay/quality must be rerun.

## Stable router full-model replay screen passes

After stable tie ordering, the two-prompt reference/vendor/vendor/reference
screen passes all within-mode logit replay checks, including five teacher-forced
positions per prompt. Warm vendor prefill measures 4.13–4.59 TPS versus
2.87–2.91 controlled-reference TPS, with zero expert loads on those warm runs.
Warm decode is about 1.76–1.78 TPS for both. Across modes all ten top predictions
match, but distributions differ (code prompt KL 0.0212, TV 0.0405). This proves
the bounded replay screen, not broader quality acceptance or released-kernel
bit parity. The optional vendor profile remains off by default. Evidence:
`records/target-vendor-stable-routing.json`; the process exits successfully.

## Optional speculative serving adapter (component checks)

`TargetBackend(speculation=True)` now loads native MTP and uses the existing
batched greedy verifier after initial target prefill/seed. Only verified target
tokens enter a bounded per-sequence pending block; the scheduler still receives
one token per step. Remaining output budget bounds verification. Request context
activation precedes both generation and pending-token delivery. Cancellation
releases the context even with buffered accepted tokens. Compiled control math
is rejected for this experimental path. The manual CLI does not expose it yet.
Three CPU/mock tests cover block draining, output exhaustion, single-output
requests and cancellation. These do not qualify real MTP HTTP serving;
released-model streaming/concurrency/EOS/error tests remain required.

## Speculative adapter boundary and cleanup checks

Six component tests now pass for accepted-block draining, output-budget
exhaustion, buffered EOS, cancellation, verification-error publication and the
context boundary. When a full native draft block cannot fit, the adapter uses
ordinary target decoding and seeds history at the actual consumed position.
Cancellation/release clears pending accepted tokens and the retained last hidden
row after releasing runtime context ownership. Verification errors publish no
tokens and do not decrement the output budget. These tests use a fake runtime;
real two-context target/MTP comparison is separately exercised by
`tests/check_serving_mtp.py`, with no HTTP/throughput claim from fake checks.

## Real speculative adapter context test passes

Two interleaved real request contexts produce exactly the same seven-token
outputs as their ordinary-target runs, using the controlled native profile.
Both finish with zero remaining budget and no pending tokens. The interleaved
phase takes 26.57 seconds including both prefills, so this is context-isolation
and output-budget evidence, not decode TPS. Record:
`records/serving-mtp-contexts.json`. The run began before the subsequent boundary
fallback/cleanup edit; those branches are separately covered by the six component
tests and are not exercised by these short requests.

The manual launcher now exposes `--mtp` as an experimental opt-in and selects
the controlled native math profile for it. It rejects `--compiled-math` together
with MTP. Default serving is unchanged. Real HTTP MTP JSON/SSE, cancellation,
pressure and broader concurrency/quality/performance acceptance remain pending.

## MTP HTTP smoke uncovered a plain-prompt failure

The manual `--mtp` server loaded and served the France JSON completion, but the
standard client's streamed Japan completion returned ` The.` rather than the
required ` Tokyo.`. The test correctly exits unsuccessfully, before chat,
concurrency and cancellation checks. The expected-text assertion is retained.
Evidence: `records/http-mtp-live.stderr` and `records/http-mtp-server.{stdout,stderr}`.
The server was explicitly stopped and released its lock. Empty success JSON is
not evidence of passing HTTP validation. An exact-prompt ordinary-target versus
MTP adapter comparison is the next diagnostic, to separate target/profile
quality from speculation or HTTP integration errors.

Backend maintenance now reports decoding mode, draft-block count, accepted
proposals and verification positions under `backend.generation`. Seven component
tests pass, including counter accounting and mode reporting. This telemetry was
added after the failed HTTP process started; its logs do not validate the new
counters. The live client now checks actual reported mode and requires MTP draft
activity in addition to its supplied mode label on future successful runs.

## Capital-prompt failure reproduces in ordinary controlled target

The exact plain France/Japan adapter comparison passes target/MTP equality for
all three requested outputs, including two interleaved contexts. Both controlled
ordinary target and MTP generate ` Paris.` for France and the incorrect ` The.`
for Japan, followed by EOS (`records/serving-mtp-capitals.json`). The equality
PASS must not be read as a quality pass. This rules out speculation as the sole
cause of this observed wrong answer; HTTP also reproduces the adapter result.
The original control-math profile comparison is the next diagnostic. The
experimental --mtp launcher currently selects controlled math and therefore
has a known failing factual smoke; normal default target serving is unchanged.

## MTP launcher restored to original control math after quality regression

The same plain France/Japan target/MTP comparison with the original control math
returns the expected ` Paris.` and ` Tokyo.` plus EOS. All requested target and
MTP outputs match, including interleaved contexts, and budgets/pending queues
finish empty (`records/serving-mtp-capitals-source-math.json`). This establishes
a concrete regression in the experimental controlled profile relative to the
original path; replay determinism alone did not establish quality. It does not
yet isolate which controlled operator or tie policy causes the regression.

The launcher no longer automatically enables `deterministic_math` for --mtp;
it retains the original target control math. This supersedes the earlier
launcher-profile description. Vendor/control optimizations remain experimental
and cannot be promoted based on their two-prompt replay screen. A fresh real
HTTP MTP smoke with this corrected launcher is being run separately, retaining
the original expected-answer assertions and checking actual generation metrics.

## Original-control MTP HTTP smoke passes

The corrected launcher passes the unchanged standard-client expected-answer
checks: JSON France is ` Paris.`, streamed Japan is ` Tokyo.`, chat replies
`OK`, two concurrent completions return the expected capitals, and disconnect
cancellation retires scheduler admission. Actual metrics confirm
`native_mtp_greedy`, five draft blocks, six accepted proposals and ten verification
positions. Record: `records/http-mtp-source-live.json`; server logs are adjacent.
The client exits zero, and the server is explicitly stopped afterward.

The final memory metrics are a cached maintenance snapshot, not an atomic
post-release audit (they still show two contexts while admission is zero).
A follow-up must wait for a fresh snapshot and check default-only context
ownership/checkpoint release, rather than infer physical reclamation from this
transport smoke. This is not a 4-active-stream, long-context, quality-corpus,
pressure-stress or throughput qualification. The experimental controlled/vendor
profile remains unqualified after its factual regression.

## Four-stream acceptance probe and authoritative context high-water count

The first four-client MTP run returns all expected capital completions, but its
new concurrency-evidence assertion fails: throttled maintenance snapshots show
at most four total contexts (including default), insufficient to prove all four
requests coexisted. The test does not relabel that as success. It stops before
its stronger cancellation cleanup checks. Evidence:
`records/http-mtp-four-live.stderr` and adjacent server logs.

ContextBank now increments a persistent peak-context count only after successful
context allocation/publication, retaining the high-water mark after release.
A CPU test proves current count returns to one while the historical peak remains
three; all four checkpoint test groups pass. The HTTP client checks this count
for 1/2/4 streams and, after cancellation, waits for one default context, zero
checkpoints, zero pinned expert versions and zero in-flight expert events.
A retry with these allocation-owned metrics is running separately. These are
ownership/completion checks, not evidence that all model allocations are freed:
weights and intentionally cached experts remain resident while serving.

The allocation-owned retry also reports a peak of four total contexts, so the
short factual workload genuinely does not demonstrate four coexisting request
contexts. No four-stream acceptance is claimed. The assertion is retained;
`records/http-mtp-four-counted-live.stderr` records this failure. The concurrency
portion now uses 12-token counting/code chat requests, first obtaining sequential
reference responses and then requiring the concurrent responses to match them
exactly. This provides a longer overlap opportunity while keeping the separate
factual JSON/SSE assertions. The longer test is running against the same live
four-capacity server; server logs therefore span both attempts. Cancellation
and post-release checks remain required after the concurrency assertion passes.

## Admission-aware readiness after sustained HTTP probe

The longer four-stream probe stops during sequential reference generation with
HTTP 503, before four-way comparison: memory PSI caused budget reduction and a
30-second recovery hold. The captured metrics show 95.2 GB MemAvailable, 71.2 GB
GPU free, no active requests/checkpoints/pinned versions or in-flight events,
and `allow_admission=false` with `recovery_hold`. This is an intentional policy
pause, not proof of an OOM or leak. Evidence:
`records/http-mtp-four-long-live.stderr` and `records/http-mtp-four-pressure.json`.

This uncovered a real readiness mismatch: /ready previously reported success
during an admission pause. It now returns 503 with the policy reason (and during
worker shutdown), while /health remains liveness. Nine HTTP component tests
pass, including pause/recovery readiness. Readiness is a snapshot, not an
admission reservation. The sustained client retries only explicit admission-
paused 503s within its existing overall deadline and reports the retry count;
other failures and all output/concurrency/cleanup assertions remain fatal.
The original server is stopped; its logs span the short and sustained probes.

## Avoid repeated PSI-only cache cuts within one pressure episode

The sustained HTTP attempt captures about 94.7 GB available and 71.0 GB GPU free,
while the expert budget has fallen from 96 GiB to about 55 GiB and resident
experts fill the reduced budget (`records/http-mtp-sustained-pressure.json`).
The policy previously applied a further 25% cut on every high-PSI poll despite
positive computed headroom. Persistent averaged PSI could therefore repeatedly
cut the cache during one stall episode, potentially increasing reload traffic.
The measurement does not establish the causal source of every stall.

The policy now permits one PSI-only 25% cut per episode, with another cut after
the configured quiet interval. A real negative computed headroom still shrinks
immediately on every sample. Admission/background pauses and the quiet recovery
hold are unchanged. Seven pressure-policy test groups pass, including repeated
PSI, renewed episodes and a physical deficit during an existing episode. This
change is not active in the already-loaded HTTP process; integrated performance
and pressure stress with it remain pending.

## Sustained four-stream MTP HTTP smoke passes

The admission-aware sustained test exits zero with four admitted requests and
an allocation-owned peak of five contexts (four requests plus default). Each
12-token counting/code chat response matches its sequential reference exactly;
the independent factual JSON/SSE and chat checks also pass. Disconnect cleanup
waits until only default context remains, checkpoints are zero, pinned expert
versions are zero and in-flight expert events are zero. Actual generation
metrics report 24 draft blocks, 61 accepted proposals and 119 verification
positions. Evidence: `records/http-mtp-four-admission-live.json` and adjacent
server logs. The server shuts down cleanly after the client completes.

There are 25 explicit pressure-admission retries. This is a bounded correctness
and ownership smoke, not good latency, throughput or pressure-stress acceptance.
It ran the previous repeatedly-shrinking pressure policy; the one-cut-per-episode
fix still needs integrated validation. No adaptive compact-tier selection or
online idle requantization is claimed. The queued FP4 expert vendor projection
microprobe is now running exclusively after server shutdown.

## Transient FP4 expert vendor GEMM feasibility passes

The synthetic gate/up and down projection shapes (2304x5120 and 5120x2304)
use unchanged packed E2M1/E8M0 weights and the same native FP8-quantized
activations. BF16 expansion preserves these tested operand values; vendor
accumulation order differs. Projection NMSE is at most 1.84e-9 in this screen.
Evidence: `records/fp4-vendor-bf16.json` (zero exit).

Including Python weight and activation expansion on every call, 32-row vendor
execution is 2.22–2.27x faster than native reference projection and 128 rows are
8.12–8.88x faster. At 1/5 rows it regresses substantially: transient conversion
cost is around 3 ms, versus native 0.15–0.19/1.03–1.07 ms. Resident vendor GEMM
alone is about 0.12–0.31 ms for the tested shapes/batches, showing that a checked
native converter could change the break-even row count. Common FP8 activation
quantization is excluded from both sides; the candidate's extra BF16 expansion
is included. This is not a complete three-projection FFN, model quality or TPS.

Next implement/check a bounded transient converter and measure actual routed
expert input cases before any runtime selection. Keep single-row native decode
and canonical compact expert storage. Do not use the fixed dense cache's strong
module keys for evictable experts: that would retain source tensors outside
expert-pool budget accounting. Any derived expert storage/workspace must have
an explicit budget/lifetime before model integration. The controlled-profile
factual regression remains separate and is not solved by this component result.

## Checked native FP4 transient expansion

A single native pass expands original row-scaled FP4/E8M0 into derived BF16,
checking every decoded value for finite exact representability. The Python entry
requires an explicit admitted byte limit for the output plus its four-byte
validity flag; no full F32/int64 intermediate matrices are allocated. Publication
waits for the validity result on the calling stream. The canonical packed weight
and scales remain unchanged and are not retained in any derived expert cache.
This is a converter component, not an integrated expert memory policy.

Every nibble and all 253 scale codes in the finite test range match a separate
Torch decoding oracle bitwise over 129,536 elements, including signed zero.
Overflow and NaN-scale examples reject publication. Workspace-cap rejection and
nondefault-stream replay pass (`records/fp4-expansion.json`). The existing native
FFI fixture also passes unchanged (`records/native-ffi-after-fp4-expansion.json`),
and all 12 core CTest groups pass after rebuilding with 32 threads.

The repeated synthetic projection screen includes native weight expansion,
validity synchronization, BF16 activation expansion and vendor GEMM on every
candidate call. It measures 1.53x speedup at five rows, 9.67–9.82x at 32 rows and
32.35–35.99x at 128 rows. Single-row execution still regresses (0.66–0.69 ms
versus native 0.15–0.19 ms), so no decode replacement is justified. Conversion
alone is 0.37–0.46 ms for the tested expert matrices. Common native activation
quantization is excluded on both sides. Record:
`records/fp4-vendor-native-expansion.json`. These are synthetic projection ratios,
not FFN/model TPS; full expert fidelity on actual routed vectors, workspace
admission/lifetime integration and model quality remain required.

## Actual routed expert full-FFN screen and bounded transient operator

The layer-36 input capture selects expert 76 as its most-used expert, with nine
actual routed BF16 input rows and their routing weights. All three original
checkpoint FP4 matrices are loaded unchanged. The complete native expert and
transient vendor expert include the same clamps/SwiGLU/routing and native FP8
activation quantization. Nine-row output NMSE is 7.47e-9, max absolute difference
0.001953125 and replay exact. Initial timings are 5.55 ms native versus 2.12 ms
transient; one-row transient regresses. Evidence:
`records/fp4-vendor-real-expert.json`. This is one captured expert, not whole-
model quality, accepted speculative TPS or a distribution-wide error bound.

`TransientFp4Projection` now provides an optional standalone operator with a
caller-specified logical workspace cap, conservative conversion/output charge,
GPU headroom guard, owning thread/device/stream checks, minimum five-row
selection and admission pause. It retains no source modules, expanded weights
or expert cache keys. It declines single rows, insufficient workspace/headroom,
invalid expansion or the different-Q8-activation profile. It remains disconnected
from normal model/cache serving. The caller must budget existing FFN tensors
and apply admission/pressure policy; the cap is logical tensor payload, not
Torch allocator reservation or a globally integrated memory governor.

The bounded 32 MiB version runs the same nine-row expert in 2.34 ms versus
5.50 ms native (about 2.35x), with identical error/replay results and a maximum
charged operator workspace of 24,602,116 bytes
(`records/fp4-vendor-bounded-expert.json`). A small resource test verifies exact
cap admission, low-row fallback, pause, foreign-stream rejection and that the
source module can be collected (`records/transient-projection.json`). Runtime
attachment, joint memory accounting, fallback overhead and full-model quality/
performance are the next gates; no default is changed.

## Opt-in routed expert prefill integration

`TargetRuntime(expert_vendor_workspace=32 << 20)` attaches one shared transient
projector to native FP4 modules loaded through the main expert pool. Compact
experts and the MTP pool are unchanged. The executor is active only for initial
prefill (start position zero), and remains inactive for decode, draft and nonzero
verification chunks. NativeLinear bypasses executor calls below the batch
threshold. Source tensors remain protected by existing expert leases/events;
there are no source-key or derived-weight caches outside the residency pool.
Compiled math is rejected with this opt-in path, including dynamic enablement.
Default runtime and manual HTTP launch settings remain unchanged.

The real leased-expert test passes the nine-row fidelity bound, single-row native
selection and scope reset after an exception. After completion and eviction,
the module weak reference clears and resident expert payload returns to zero
(`records/pool-vendor.json`). The memory controller reserves the full configured
transient cap in upcoming-work calculations, reports its stats and pauses
selection on memory/admission pressure or missing telemetry. The real-cache
pressure test passes with the projector configured
(`records/memory-expert-vendor-controller.json`). Existing FFN/context tensors
still belong to their own admission budgets; allocator reservations are separate.

A four-prompt full-target screen is running with original control math, comparing
native/vendor/native prefill, factual answers and teacher-forced distributions.
It also asserts no transient calls during decode. This component integration is
not a model-quality, MTP or end-to-end TPS acceptance result.

## Timing audit for vendor target screens

The target vendor screens stopped their step timers immediately after the
asynchronous forward call, before final token materialization/device completion.
Consequently the earlier rates from `tests/check_target_vendor.py` (including
the 4.13–4.59 versus 2.87–2.91 prefill comparison) are provisional host-return
measurements, not accepted completed-GPU TPS. The first in-progress
`check_target_expert_vendor.py` pass has the same defect; retain its quality
results but do not use its rates as completed inference throughput.

Both screens now synchronize the owning device before and after each measured
forward and identify completed-device timing in their future output. This fixes
measurement only, not runtime performance. The isolated GEMM/converter/real-expert
measurements already synchronize their CUDA events or wall-clock endpoint and
are unaffected. The accepted-output speculation benchmark also explicitly
synchronizes at its measured endpoints. No blanket claim is made about other
historical timers without auditing them. A new synchronized expert-prefill
screen is required after the current process completes.

## Expert-prefill model quality screen fails; do not promote

The first four-prompt screen exits unsuccessfully. All native factual runs stay
stable. Vendor prefill changes France's third teacher-forced prediction from EOS
to a space (top-one agreement 2/3, mean TV 0.3743); Japan retains its three top
predictions but mean TV is 0.2103. Counting and code pass this narrow screen
(mean TV 0.00101 and 0.01772). There are 1,290 transient projection calls, none
in decode, and maximum charged workspace 25,611,268 bytes. Evidence:
`records/target-expert-vendor.json`. Its rates have the asynchronous timing defect
identified above and must not be used as completed inference TPS. A synchronized
performance rerun alone cannot resolve this quality failure. Normal serving
remains unchanged and no deployment qualification is claimed.

An independent float64 dot-product oracle on the captured layer-36/expert-76
projections rounds exactly to native BF16 outputs for all 87,552 tested elements.
Vendor GEMM differs at three gate, one up and three down elements, with very
small NMSE (`records/fp4-expert-float64-oracle.json`). This local result supports
investigating accumulation/rounding rather than format corruption, but it does
not isolate the cause of the separate France/Japan divergence or qualify every
expert/input. Small operator NMSE did not suffice to qualify full-model behavior.

A standalone grouped-GEMM prototype is now testing BF16 operands with FP32
outputs in 32-element K blocks followed by ordered F32 accumulation. PyTorch's
BF16 mm/bmm FP32-output calls execute on this GPU in a local capability probe.
The prototype uses existing vendor GEMM and Python reduction, with separate
unintegrated workspace; no performance or quality result is assumed until its
oracle and full-FFN records are inspected.

## Grouped vendor GEMM restores exact captured expert outputs

The 32-K-block vendor BF16/FP32-output prototype matches all 87,552 float64-
rounded projection outputs and the complete nine-row captured FFN exactly.
Replay is also exact (`records/fp4-expert-grouped-oracle.json`, zero exit).
With Python ordered group reduction it takes 4.78 ms for the nine-row expert
versus 5.48 ms native, only about 1.15x faster; single-row execution regresses.
This establishes a promising arithmetic decomposition in this case, not general
kernel parity, global quality or a useful deployment speedup. Next replace
Python's per-group reduction launches with a small ordered native reduction,
validate against more inputs/oracles and rerun the full-target factual and
distribution gate. The faster flat-GEMM prefill path remains unqualified.

## Ordered native reduction and opt-in grouped expert prefill

`NativeOps.ordered_groups` replaces per-group Python launches with one HIP
operation: sequential F32 additions in original group order, then BF16 rounding.
2,600 outputs match explicit additions bitwise, including cancellation-heavy
values, tail sizes, a nondefault stream and invalid-input/native dimension-
overflow rejection (`records/ordered-groups.json`). Existing native FFI fixtures
remain exact (`records/native-ffi-after-ordered-groups.json`).

The actual nine-row expert still matches all float64-rounded projections and
the full native FFN exactly. With the new reduction it takes 3.81 ms versus
5.45 ms native, about 1.43x faster (`records/fp4-expert-grouped-native-oracle.json`).
GEMM/layout/conversion costs remain substantial; a component win does not yet
prove useful model TPS. A separate transient FP64 GEMM probe matches this case
but takes about 11.0 ms, slower at nine rows; no FP64 path is selected. Larger
FP64 batches remain untested (`records/fp4-expert-double-oracle.json`). Canonical
checkpoint storage remains unchanged in all these probes.

`expert_vendor_grouped=True` with an explicitly admitted workspace now selects
the grouped BF16/F32-output GEMM plus ordered native reduction, separately from
the unqualified flat-GEMM path. It includes conservative additional layout and
F32-partial payload in its logical charge. The pool test with 128 MiB cap has
85,059,076-byte peak charge, exact FFN outputs, native one-row fallback, scope
restoration and actual source-module eviction (`records/pool-vendor-grouped.json`).
It remains initial-prefill-only and disabled by default. The synchronized
four-prompt target screen is running with this actual mode asserted; factual,
distribution and decode-selection gates are unchanged. Full-model quality and
performance remain unproven.

## Synchronized grouped expert-prefill target screen passes, speed gain modest

The grouped four-prompt native/vendor/native screen exits zero with completed-
device timing (`records/target-expert-grouped.json`). France and Japan retain
expected text/EOS and identical tested distributions. Counting retains all top
predictions with zero mean TV against its first native pass; code retains all
top predictions with mean TV 0.003293. Repeated native counting itself has TV
0.0001518, so strict full-model bit parity is not established. This is twelve
teacher-forced positions, not a general model-quality/perplexity qualification.

The opt-in mode executes 1,263 transient projections, none in decode. Maximum
charged workspace is 99,339,268 bytes under the 128 MiB cap. Warm vendor/reference
prefill is 3.006/2.891 TPS for counting (0/1 expert loads respectively) and
2.892/2.876 TPS for code (1/0 expert loads). Capital-prefill rates slightly
regress, about 2.50–2.52 versus 2.55 TPS. Decode is about 1.61–1.62 TPS.
These are single warm comparisons with small cache differences; no robust large
speedup is claimed. Cold runs are explicitly much slower in the record and
must not be compared with warm vendor runs as an optimization gain.

The grouped decomposition resolves this small screen's flat-GEMM failure, but
absolute performance remains poor. No default/HTTP flag is changed. Next address
larger expert batches without exceeding the workspace cap (bounded row chunks
rather than declining the whole batch), validate arithmetic across row shapes,
and then profile a larger qualified workload. Short-prompt expert acceleration
alone has not met the useful-prefill/decode goal. Automatic adaptive tier policy,
accepted speculative sample capture and idle orchestration remain unfinished.

## Budget-selected row chunks extend grouped expert batches

Grouped projections now expand a weight once and process bounded row chunks,
reusing scratch before the next chunk. The configured maximum is 32 rows;
affordable chunk size is calculated from the logical workspace budget, including
the full returned output and a conservative copy charge for noncontiguous input.
Thus a tighter cap can select smaller chunks before declining the operation.
No source/expanded-weight cache is introduced. Per-row K-group accumulation and
one BF16 output rounding remain unchanged. Partial output is never published
if a later activation chunk fails its representability check.

The full actual expert test remains exact versus native and replay at 1/9/31/
32/33/128 rows (`records/fp4-expert-chunked.json`). Additional row counts repeat
the original nine captured vectors/routing weights; this is not a larger unique
sample distribution. Complete-FFN speedups are about 2.44x at 31 rows, 2.53x at
32, 1.99x at 33 and 2.90x at 128. Peak charged workspace is 122,142,724 bytes,
below 128 MiB. These timings include transient conversions and completed GPU
work; they remain component results, not model TPS.

A separate test verifies 10,465 exact outputs with noncontiguous inputs/tails,
a seven-row budget-selected chunk size (five chunks for 33 rows), unpublished
late-chunk failure and math-flag restoration (`records/grouped-chunks.json`).
The existing flat resource checks and grouped leased-expert eviction/scope/
decode checks pass after the refactor (`records/transient-projection-after-chunks.json`,
`records/pool-vendor-after-chunks.json`). The earlier four-prompt target screen
predates this refactor; a larger model workload still needs quality/performance
validation. Defaults and HTTP launch options are unchanged.

## Synchronized 128-token grouped-prefill screen passes

The larger single-prompt screen passes with identical tested distributions and
all three teacher-forced predictions for both grouped and repeated native runs.
Input token IDs are retained for reproducibility. Cold native prefill is 2.026
TPS with 3,613 expert loads. Warm grouped prefill is 3.845 TPS versus warm native
3.276 TPS, both zero loads (about 17.4% faster). Decode is 1.599 versus 1.615 TPS.
Do not compare cold native with warm grouped as a kernel speedup. Record:
`records/target-expert-grouped-128.json`. Peak charged workspace is 122,124,292
bytes under 128 MiB, with 4,638 transient projections and 5,520 row chunks.
This qualifies this small longer screen, not corpus/MTP/large-context performance.

The test supports an explicitly bounded larger prompt and emits per-mode start/
end records to stderr so completed partial results remain reviewable while a
later mode runs. GPU completion remains inside every timing interval. The manual
launcher now exposes `--expert-prefill-gemm` with a separate positive workspace
limit; compiled execution is rejected and defaults stay native. Help/invalid-
combination checks pass, but a live HTTP run with this new flag remains pending.

A separate standalone contiguous-layout packing probe preserves the captured
expert/oracle exactly, but takes about 12.9 ms for nine rows and 15.0 ms for 32
rows, worse than the selected strided/chunked operator. At 128 rows its full-
partial prototype takes 22.6 ms, but uses different unintegrated workspace and
is not a drop-in 128 MiB comparison (`records/fp4-expert-packed.json`). No packing
change is selected from this limited screen; optimized packing/converter fusion
and wider layout tuning remain untested. Existing vendor kernels are reused.

## Bounded accepted-route journal foundation

`RouteJournal` adds per-layer bounded logical routing windows and hot-expert
counts, with one global provisional-event cap and bounded transaction count.
Rollback discards provisional routes, valid-prefix replay can refill the same
transaction, commit publishes only surviving rows, and abort publishes nothing.
Raw request IDs are hashed; no prompt/token/input-vector payload is retained.
Publication ordinals preserve accepted publication order across per-layer windows.
Eviction/drop counters explicitly indicate incomplete retained history.

Five CPU tests cover rollback/replay, independent layer windows and count
retirement, shared pending capacity, abort, metadata validation, request-ID
privacy and publication order. The tests are registered with CTest; all 13 core
test groups pass (`records/core-after-routes.log`). This component is not yet
connected to actual model routing or used for automatic cache promotion. Its
logical accepted-route history deliberately excludes discarded verification
work and is not a physical cache-load/access trace. Real routing integration,
capacity simulation, accepted input sampling and automatic policy remain pending.

## Manual grouped-prefill + MTP HTTP smoke passes

The real manual launcher with both --expert-prefill-gemm and --mtp passes the
standard OpenAI-client JSON completion, SSE completion, chat, sustained two-
request comparison and disconnect cleanup. Expected capitals and chat `OK`
remain unchanged; concurrent responses match sequential references. Peak context
count is three (two requests plus default); completion returns to one context,
zero checkpoints and zero pinned/in-flight expert uses. Actual metrics confirm
native MTP (17 draft blocks, 42 accepted proposals, 82 verification positions)
and grouped prefill (2,808 projection calls/chunks, inactive after prefill,
99,422,212-byte peak charge under 128 MiB). Evidence:
`records/http-mtp-grouped-live.json` and adjacent server logs. The server is
explicitly stopped after the successful client exits.

There are 23 reported admission-pause retries, despite the one-cut-per-episode
policy now being active. This is correctness/ownership evidence, not good
latency or pressure-stress acceptance; admission behavior still needs diagnosis
under a representative workload. This combined flag has not been qualified at
four active streams or large context. The client now requires actual grouped
execution and budget stats when --expect-expert-gemm is supplied, rather than
trusting the launch flags alone. Default launch remains unchanged.

## Routing journal connected to target and speculative transactions

An optional `route_journal=RouteJournal(...)` now records main-model choices
from the CPU indices already required by expert dispatch. Each ordinary forward
stages its routes and publishes only after successful GPU completion. A
speculative transaction retains provisional rows until commit; rollback clears
them before valid-prefix replay. Failed forwards, reset, context release and
runtime close discard their pending rows. No MTP draft routes are counted as
main-model usage. Journal geometry is checked against the checkpoint and source
binding prevents mixing checkpoints or relabeling unbound existing history.

Seven CPU journal/proxy tests and all 13 CTest groups pass. The real batched
verifier covers acceptance, rejection, budget/EOS and injected failure, with
1,800 committed rows, 1,040 discarded provisional rows, zero drops and no pending
transactions (`records/routes-greedy-verification.json`). This run predates the
provenance-only binding guard. The subsequent real lifecycle test verifies that
guard against the actual checkpoint, exact forward row counts, rollback/reset/
release/close cleanup and independent request identities: 400 committed rows,
120 discarded rows, zero drops/pending (`records/routes-runtime-lifecycle.json`).

Enabled journal summaries appear under backend metrics `routes`; eight serving
adapter component tests pass including opt-in metrics/source identity. No CLI
flag enables tracing yet, and defaults collect nothing. Tracing deliberately
synchronizes GPU completion before publication and must not be treated as free
benchmark instrumentation. Event caps/drop counters still matter: large prefills
can exhaust provisional capacity, so incomplete history is not suitable for
unqualified hotness/locality conclusions. Live multi-topic traces, capacity
simulation and policy selection remain pending. This collects route metadata,
not accepted input vectors for calibration; speculative sample staging remains
unfinished.

## Balanced provisional route windows under small caps

Provisional staging now keeps a bounded recent window for each layer, rather
than filling a flat queue with the earliest layer-major prefill rows. Its
per-layer quota is limited by the global event capacity; the configured cap
must admit at least one row per layer. Multiple open transactions still share
one global cap and may drop rows under contention, which is reported. Accepted
logical-row count is separate from the number of published retained rows;
staging overwrites, global drops and final history eviction are distinct metrics.
Publication order is preserved across the retained layer windows.

Eight CPU journal tests cover long layer-major staging, recent-tail retention,
shared transaction capacity and rollback/publication invariants. All 13 core
CTest groups pass (`records/core-after-balanced-routes.log`). The real lifecycle
test with only 120 pending slots retains three rows per layer for each five-token
prefill, covering all 40 layers. It reports 400 accepted rows, 240 published
retained rows, 160 staging overwrites, zero global drops and no pending state;
rollback/reset/release/close checks pass (`records/routes-balanced-runtime.json`).
The observed/provisional logical-count telemetry fields were added afterward
and checked in the CPU suite; they do not change model execution.

This fixes a collection bias, not automatic cache policy or a full locality
study. Compacted history is explicitly incomplete and cannot be used as an
exact physical cache-traffic trace. A multi-topic pilot with enough capacity
to avoid compaction is the next step for resident-coverage analysis. No inference
math, default collection settings or serving launch options change.

## Three-topic routing pilot and static resident coverage

The completed math/code/story pilot captures 64 input tokens and eight generated
outputs per request: 8,520 logical rows, with no drops, compaction or history
eviction (`records/routes-topic-pilot.json`). The uniform 18,800,640-byte native
expert footprint is independently verified against all 15,360 main experts in
the catalog. The collector now derives/checks those footprints and saves progress
after each case. Collection is instrumented reference execution, not a TPS or
quality benchmark. No MTP, compact tier or policy changes are enabled.

`tools/analyze_route_pilot.py` validates completeness/provenance and fits static
expert sets using only training observations. It evaluates other-topic holdouts
and chronological same-request prefill-to-decode transfer separately. It leaves
unobserved spare capacity unassigned; no demand loading or cache refill is
simulated. A separately labeled held-out oracle uses future observations and
is an optimistic ceiling, not a deployable policy. Five CPU analysis tests cover
information separation, budgets/phases and incomplete/invalid capture rejection;
all 14 core test groups pass (`records/core-after-locality.log`).

Expert-only logical payload budget and decode-selection coverage in this pilot:

| Budget | Own prefill selects resident set | Other two topics select resident set |
| --- | --- | --- |
| 8 GiB | 42.1–55.3% | 14.8–16.6% |
| 16 GiB | 59.9–69.1% | 19.3–27.2% |
| 32 GiB | 77.4–83.7% | 25.9–37.8% |
| 64 GiB | 89.2–93.4% | 25.9–38.4% |
| 96 GiB | 90.1–93.4% | 25.9–38.4% |

These are static selection-coverage fractions, **not physical cache hit rates**,
latency predictions or GPU memory admission recommendations. The other-topic
folds are offline cross-validation, not chronological online training. Large
budgets can exceed the observed training set, leaving unused slots; an actual
adaptive cache can demand-fill them. Each topic has only seven decode inputs,
so the 32 GiB future-aware oracle trivially fits all observed decode selections.
Dense/MTP/KV/library storage is excluded. Complete curves are in
`records/routes-topic-coverage.json`.

The result supports testing request-local prefill priors with continuing decode
updates rather than relying on one static global learned set. It does not prove
that this will outperform dynamic LRU or justify precision changes. A longer
capture (up to 128 generated outputs per topic, EOS respected, total process
capped at 600 seconds) is running in `records/routes-topic-long.*`. The expanded
collector also checks finite logits. No longer-horizon result is assumed yet.

## Longer routing capture and reclaimable retention preferences

The longer three-topic capture completed within the 600-second process limit:
64 input tokens each, 11 math outputs (EOS), and 128 code/story outputs each.
`records/routes-topic-long.json` passes the complete-capture analyzer with no
missing route windows; `records/routes-topic-long-coverage.json` contains the
held-out curves. At 32 GiB of expert payload, own-prefill frequency covers
69.4–74.1% of subsequent decode expert selections, versus 14.7–40.0% when
trained on the other two topics. At 64 GiB those ranges are 82.2–85.8% and
24.8–55.0%. These are static selection coverage measurements, not physical
cache-hit rates, realistic prompt quality, or TPS results. Instrumented capture
synchronizes the GPU and must not be used as a throughput benchmark.

`GpuExpertPool.set_preferred_versions` now supplies bounded, source-checked soft
eviction preferences for immutable native/sidecar identities. Eviction retains
LRU ordering within cold/preferred groups. A preference never loads an expert,
changes its precision, pins its allocation, or prevents reclamation when the
budget requires it. Outstanding leases and GPU events continue to take priority.
Invalid preference updates leave the previous set intact; closing clears it.

Three CPU regression cases pass. The real checkpoint three-expert GPU check
also passes: cold victim first, preferred allocation reclaimed under pressure,
live lease preserved, and zero resident/reserved payload after final reclamation.
Evidence: `tests/check_retention_pool.py`, `records/retention-pool.json`.
All 14 existing CTest groups pass. This is a policy primitive only: automatic
request-local preference selection and online comparison against default LRU
remain to be implemented. Default serving still has no preferences; no speedup
or automatic mixed-precision qualification is claimed.

## Request-local retention policy and chronological replay

`RequestRetention` now maintains bounded prefill and recent-decode route windows
per active request, balancing each phase and request by normalized selection
frequency. Input batches validate atomically; request count and window sizes are
bounded. `RouteJournal.accepted_after` supplies immutable retained accepted rows
without prompt/token export or deep-copying dictionaries. Journal truncation can
still omit old rows; this is an advisory policy, not a lossless route subscriber.

Chronological replay scores each decode position before observing its routes.
At 32 GiB payload capacity, updated preferences cover 78.5%/79.0%/82.1% of
math/code/story decode selections, versus 74.1%/69.4%/70.3% with frozen prefill
preferences. See `records/request-retention-replay.json` and its replay tool.
This is logical-selection coverage, not physical cache hits, transfer-cost
modeling, or TPS. Three policy tests and eight existing journal tests pass.

An opt-in `TargetRuntime(retention_policy=..., route_journal=...)` integration
refreshes preferences after ordinary accepted forwards and speculative commits,
never provisional verification. It maps choices through the existing immutable
precision manifest and does not change precision. Reset/release remove request
ownership; close clears policy history. The policy must be fresh at construction.
No CLI/default change is made. A short real-model lifecycle qualification was
started separately; its result must be inspected before claiming this integration
passes. Physical performance and default-policy selection remain open.

### Retention lifecycle qualification and layer-balanced windows

The initial opt-in real-model lifecycle test passed: 400 published accepted rows,
120 discarded provisional rows, zero pending/dropped rows, and request ownership
cleared on reset/release. `records/request-retention-runtime.json` records that
initial implementation, before the refinements below; it is not qualification
of subsequent source edits.

Review found that a single FIFO per phase could retain only the last layers of
a long layer-major prefill. Policy windows are now independently bounded to 64
rows per layer per phase, with at most 40 layers and 384 experts. Scores also
normalize by the number of populated phases so a request with prefill+decode
has equal total weight to a prefill-only request. Failed default/active-context
release is validated before changing retention ownership. Five CPU regression
cases pass, including layer-major overflow and equal request weighting. The
chronological replay artifact was regenerated for this implementation. A fresh
real-model lifecycle run with these changes is pending; no TPS claim follows.

The revised per-layer/equal-request policy also passed the real-model lifecycle
check (`records/request-retention-layered-runtime.json`): 400 accepted route
rows published, 120 provisional rows discarded, no pending/dropped rows. The
check verifies nonempty preferences after prefill, rejected default-context
release preserving ownership, reset/release cleanup, and empty policy state on
close. It does not yet measure physical cache misses or TPS, test automatic
precision changes, or qualify multiple long-lived requests. Normal serving
still leaves this policy disabled.

## Paired physical retention experiment started

`tools/benchmark_retention.py` runs off/on/on/off policy comparisons on one fixed
64-token code prompt and 16 teacher-forced decode inputs from the completed
route capture. Both modes retain identical route tracing/synchronization and
native kernels, with an 8 GiB GPU expert budget to exercise eviction. Each run
resets the request and routing journal, drops GPU expert residency and reduces
CPU cache budget to zero before restoring it. OS page cache is uncontrolled;
in-flight speculative CPU IO is not explicitly drained, so do not interpret
this as a storage-cold benchmark. Outputs include device-complete prefill/decode
wall time, actual GPU expert loads/evictions, per-step loads and logits equality.
No MTP or quantization change is included.

The corrected experiment is running under the shared GPU lock and 600-second
process limit. An earlier launch was interrupted during model construction to
fix run-to-run journal isolation and produced no usable measurements. Inspect
`records/request-retention-benchmark-8g.json` and process completion before
claiming a performance result. RUNNING/partial artifacts are not acceptance.

## Provisional expert-input sample staging

`SampleTransactions` now owns separate bounded sample reservoirs for speculative
verification. The parent SampleBank cannot see provisional vectors. Rollback
clears staged vectors, commit re-admits them through parent priority/split/pause
checks, and abort/close release the reservoir. Reservoir quotas total at most
16 MiB (1 MiB per transaction); exhausted quotas skip sampling without blocking
generation. This is conservative payload/metadata accounting rather than RSS.
Pause checks clear staged payload and avoid new vector copies. SampleBank now
has a clear operation that preserves independent pause reasons.

The runtime integrates this observer at verification boundaries, synchronizes
before accepted publication, and clears staged data on failed forwards,
rollback, reset, context release and shutdown. Previously speculation disabled
input sampling entirely. Four new CPU tests cover commit-only publication,
rollback/replay/abort, quota/pause lazy-copy behavior and request binding. All
16 CTest groups pass, including the newly registered retention policy tests.

Real-model validation of this new integration remains pending the active GPU
benchmark. `tests/check_routes_runtime.py --samples` now checks provisional
invisibility, accepted publication and lifecycle cleanup. These component tests
do not qualify actual MTP verification sampling, idle orchestration or automatic
mixed-precision quality decisions. No default sampling configuration changed.

### Physical retention benchmark complete: fewer loads, modest warm speed gain

`records/request-retention-benchmark-8g.json` completed off/on/on/off, with
identical teacher-forced logits in all four runs. Decode expert loads were
2580/2429/2429/2580: retention reduced loads by 5.85%. Decode TPS was
0.632/0.730/0.723/0.715. The first off run also had much slower prefill
(1.30 TPS versus 2.13–2.15 later), indicating cold initialization/storage effects.
Compare the later on runs with final off conservatively: approximately 1.1–2.1%
faster decode, not the initial pair's 15% headline. Aggregate off/on decode TPS
was 0.671/0.726 but is biased by that first cold run. More workloads, order
repetitions and useful-memory-budget comparisons remain necessary.

The reduction in physical loads supports keeping the opt-in retention policy,
but these results do not justify calling it a major performance fix or enabling
it by default. The 8 GiB stress configuration is substantially slower than the
previous 96 GiB native runtime, and absolute performance remains inadequate.

### Sample staging real-model lifecycle and pressure checks pass

`records/sample-transactions-runtime.json` passes the short real-target
transaction test with retention and sampling together: 93 accepted samples
published, 279 provisional samples discarded, zero pending transactions and zero
staging payload/reservations after close. It verifies provisional invisibility,
rollback, explicit accepted commit, reset and context-release cleanup. This
exercises the runtime transaction machinery used by MTP, but not an actual MTP
accept/reject run; that qualification remains open.

The pressure controller now explicitly clears provisional sample payload on
pressure/background pauses and missing telemetry, without ending the active
verification transaction. `records/sample-transactions-pressure.json` passes
injected-pressure checks with real GPU expert allocations, including staged
payload reclamation in both pressure and missing-telemetry paths. Quotas remain
reserved for replay until transaction end; they are accounting limits, not live
payload. A fifth CPU sample-transaction test covers replay after reclamation.
HTTP backend maintenance now exposes `sample_transactions` statistics when
configured; all nine serving speculation component tests pass, including the
new metrics check. Sampling remains opt-in; idle calibration orchestration and
quality-approved precision policy are still incomplete.

## Actual batched MTP sample qualification passes

`tests/check_greedy_speculation.py --batched --routes --samples` passed on the
released model. Tests cover fully accepted proposals, forced first/later
rejection, output-budget and EOS truncation, injected failure after draft KV
mutation, and native MTP proposals. For every synthetic accept/reject case,
retained parent samples are nonempty and all positions belong to the committed
prefix. Failed verification publishes no samples and releases staging quotas.
Routes have 1800 accepted rows, 1040 discarded provisional rows, no pending
transactions and no drops. See `records/sample-transactions-mtp.json`.
This qualifies short batched verifier sample semantics, not long-context drift,
representative MTP speed or automatic quantization quality.

## Decode vendor projection experiment queued

The existing native decode profile attributes approximately 198 ms of summed
GPU kernel duration to FP8 projections (out of 547 ms total); two 40-layer
projection shapes account for about 88 ms. A new opt-in test flag now permits
`check_target_vendor.py --decode-vendor --source-math --vendor-gib 12`, testing
the existing bounded BF16 vendor expansion during decode while retaining
original control math. Both kernels preserve source FP8 operand values, but
reduction order may still change logits, so speed alone cannot qualify this.
The test runs reference/vendor/vendor/reference for two fixed teacher-forced
prompts, synchronizes GPU work for timing, checks repeated-mode equality and
reports cross-mode distribution errors. It is running under the GPU lock and
600-second limit; inspect `records/target-vendor-decode-source.json` and terminal
process state before using any result. No default/runtime code change is made.

## Idle-owned quantization and calibration coordinator

`IdleCalibration` now selects main experts with sufficient disjoint training and
validation coverage, starts server-owned initial quantization for native experts,
and advances existing complete-FFN calibration one owner-thread chunk at a time.
It waits for an idle grace period, limits empty scans, retries experts only after
a cooldown, and cancels calibration/quantization on foreground work or pressure.
Failures become maintenance status rather than terminating generation. It never
publishes a candidate into serving precision: existing local/global quality
requirements remain mandatory. In particular, current FP2S candidates have not
met the quality target.

The scheduler now supplies an optional background hook only after inspecting
active/pending requests, outside its admission lock. A new concurrency test
verifies incoming requests can queue while an idle step is in progress, and the
next foreground iteration cancels background work. One already-running chunk
can still delay a newly arriving request; there is no fixed wall-time guarantee
for that chunk or storage IO. Backpressured active streams count as foreground.

`TargetBackend.enable_idle_calibration(root)` configures a dedicated bounded
quantization service and connects its sidecar store to the expert pool. It
requires sampling and no existing sidecar store; setup stays opt-in through a
backend factory. Status is exposed in HTTP backend metrics, and shutdown closes
the coordinator/service before the model. No CLI/default launch change yet.
Three idle-policy tests, seven scheduler tests, all 17 CTest groups and nine
serving component tests pass. A real single-expert/synthetic-input idle pipeline
check is running; no actual-workload or HTTP idle qualification is claimed yet.

The source-control-math vendor decode experiment failed at its existing
`deterministic_math=True` requirement before any vendor comparison. The empty
JSON and stderr preserve the failure; there is no valid new decode speed/quality
measurement. The test now rejects this unsupported combination before loading
the model. The runtime guard is retained.

The real expert idle-coordinator pipeline check passed
(`records/idle-calibration-expert.json`): initial artifact acquisition,
importance fitting, asynchronous candidate quantization and eight GPU scoring
steps completed without changing the serving manifest (epoch zero). The fitted
candidate was rejected for absolute error, as expected from prior FP2S evidence.
This verifies coordinator mechanics on main/0/0 and synthetic disjoint samples,
not useful model quantization, actual request-distribution improvement or HTTP
idle/foreground latency. The serving model continues using its existing formats.

## Manual combined serving configuration

The foreground launcher now accepts `--retain-experts` and
`--idle-quantization-dir`, requiring sampling for the latter and rejecting
unqualified compiled-mode combinations before loading weights. The backend
factory closes the model if idle-service setup fails. Request-local ownership
counts are exposed under `backend.retention` alongside staged-sample and idle
status. See `docs/MANUAL_ADAPTIVE_SERVING.md` for the exact manual command and
current limitations. No automatic startup or default precision change is added.

All 17 core groups and 10 serving component tests pass; the new component test
checks idle work honors foreground state and pressure telemetry. A real combined
HTTP smoke is running with MTP, grouped prefill, retention, dense input sampling
and idle artifact generation configured. It checks standard JSON/SSE/chat,
two concurrent requests, disconnect cleanup, zero request-owned retention/staging
state afterward and maintenance errors. The result is pending; this is not yet
acceptance of the combined live configuration or actual HTTP-triggered tuning.

### Live observation: IO-only contention must not starve input capture

The running combined server reports IO PSI above the background threshold while
MemAvailable and GPU free memory remain ample. Existing policy correctly stops
background IO, but also paused SampleBank because capture was tied to
`allow_background`. Accepted-input capture itself issues no disk reads, so
streaming experts could indefinitely prevent the runtime from collecting its
adaptive observations.

Capture admission now follows `allow_admission && !pressured`; IO-only pressure
continues to stop prefetch, idle quantization and calibration. Memory pressure,
recovery admission holds and missing telemetry still pause capture. The real
allocation pressure check now includes an IO-only case asserting capture resumes
while prefetch stays disabled. This source change is not active in the running
HTTP server and is not yet GPU-qualified; its test must run after that server
releases the shared lock. No completed live result is claimed here.

## Grouped FP8 projection component probe queued

The flat vendor FP8 path cannot currently be exercised with original control
math through the runtime guard, and flat accumulation can change BF16 results.
`tests/check_vendor_bf16.py --grouped` now probes K=32 BF16 vendor partial dots
with native ordered F32 group reduction, analogous to the qualified FP4 prefill
component. It tests random FP8 weights/scales and BF16 inputs at realistic dense
shapes and 1/5/32/128 rows, with row chunks of at most 32. It reports exact output
agreement, NMSE and steady-state device timings against native FP8. Weight and
activation expansion costs are excluded; this is not a production cache budget
or full-model performance claim. No runtime dispatch is changed.

The probe and the IO-only capture allocation regression are queued under the
shared GPU lock behind the live HTTP test. Both processes are individually
limited to 600 seconds once they acquire the lock. Their results remain pending;
do not infer success from the queued command or empty output files.

## Combined manual adaptive HTTP smoke passes; latency remains poor

The live combined test completed successfully and the foreground server was
explicitly stopped with clean Uvicorn shutdown. Evidence:
`records/http-adaptive-live.json` and adjacent server/client logs. MTP, grouped
prefill, soft retention, sampling and idle configuration ran together through
standard-client JSON/SSE/chat, two simultaneous contexts and disconnect cleanup.
There were 17 draft blocks, 42 accepted drafts and 82 verification positions;
535 staged samples committed, 279 discarded, 10 sampling transactions skipped.
Afterward all request-owned retention rows and staging reservations were zero.
Idle state had no eligible calibration samples and no errors: this does not
qualify real-request-triggered fitting or precision publication.

There were 177 admission retries, substantially worse than a useful latency
result. Dense sampling was intentionally enabled for coverage; the run also
used the earlier IO/capture policy loaded before the source fix. Do not present
this as an optimized serving result or evidence for subsequent source edits.
`records/io-capture-pressure.json` separately passes the revised real-allocation
pressure test: IO-only stalls permit capture while disabling prefetch; real
memory pressure and missing telemetry still clear samples/staging.

## Ordinary forward sample publication is now transactional

Review identified that non-speculative prefills previously wrote directly into
the parent sample reservoir before forward success. They now use the same
bounded staging mechanism and publish only after GPU completion. Failed ordinary
forwards abort their samples; explicit verification still owns the longer
transaction. No-sampling defaults add no extra synchronization. The real model
lifecycle test now injects an output-head failure after routed vectors have been
staged and checks parent invisibility, route rollback and quota release. All 17
core groups pass; this expanded GPU lifecycle test is queued and not yet accepted.

## Grouped FP8 probe: useful prefill candidate, decode regresses

`records/fp8-grouped-vendor-probe.json` completed successfully. At 32/128 rows,
K=32 grouping plus ordered reduction is 2.65–9.76x faster than native FP8 across
the three synthetic dense shapes, excluding expansion costs. Single-row speedup
is only 0.17–0.57x, so this should not replace decode. Five-row behavior varies
(0.64–2.41x); a prefill candidate needs a minimum-row/shape decision.

Eleven of twelve cases are bit-exact. The 128x8192 input /5120-output case is not
bit-exact despite very small NMSE; grouping therefore does not guarantee native
FP8 equality. This is neither full-model quality qualification nor proof that
existing deterministic-control requirements can safely be removed. The next
meaningful performance step is bounded prefill-only integration and actual
teacher-forced/native-control quality comparison, rather than more tile tuning.
No production dispatch has changed.

The expanded real-target ordinary-forward sample test passes
(`records/samples-ordinary-transaction.json`): the injected head failure observes
nonempty staged vectors and an empty parent, then aborts without publishing
routes or samples. Reset recovers, and shutdown leaves zero staging transactions,
charged payload and reservations. Overall test totals are 279 committed samples
and 372 discarded samples. This checks the new ordinary-forward behavior in
addition to earlier explicit-verification lifecycle tests; combined HTTP with
this newest source still needs requalification.

## Bounded grouped FP8 prefill integration (experimental)

`DenseVendorCache(grouped=True)` now performs K=32 vendor partial dots and
native ordered group reduction in row chunks selected from a separate 128 MiB
logical workspace budget. Accounting includes full BF16 output, partial F32
dots, ordered-reduction output and conservative activation temporaries; library
internal workspace/allocator reservations are separate. Source FP8 bytes/scales
remain canonical and derived BF16 weight residency stays LRU/budgeted. Fewer
than 32 rows fall back; runtime grouping is restricted to initial prefill.

`TargetRuntime(dense_vendor_grouped=True)` permits this opt-in path with original
control math. Deterministic full-accumulation flags are scoped around individual
vendor dots and restored; the existing flat-cache deterministic-profile guard
remains. Compiled integration and non-prefill grouped dispatch stay rejected.
No default or manual HTTP flag changes are made.

The small real-GPU cache test passes exact output/slicing, single-row fallback,
late-chunk extreme-scale fallback, budget rejection before weight admission,
math-flag restoration and pressure reclamation. Peak logical workspace is
127168 bytes under its 131072-byte test budget. Evidence:
`records/grouped-dense-cache.json`. All 17 core groups and two vendor-math tests
pass. This does not qualify model outputs or larger source distributions.

The first full-target screen was interrupted after discovering old prompts had
only 16–18 tokens, below grouped dispatch's 32-row minimum. The corrected test
lengthens prompts and requires actual candidate call counts. It is now running
reference/vendor/vendor/reference with original control math, a 12 GiB derived
cache and device-complete timing, under the shared lock and 600-second limit.
Inspect `records/target-dense-grouped-source.json` before claiming quality or
performance acceptance; it is currently pending.

### Paired-screen observability

The paired dense-cache test now has an optional `--progress PATH` atomic
checkpoint after each completed run. This partial artifact deliberately remains
RUNNING and cannot substitute for final stdout/terminal acceptance. It retains
completed per-run timing and replay evidence if a later run times out. Future
runs also record per-run vendor call deltas and require every vendor run to
actually execute the candidate, rather than accepting a cumulative counter from
an earlier run. A finite-logit assertion runs outside the timed interval.
These diagnostic edits are not loaded in the already-running grouped source-math
screen. All 17 core groups still pass; the live screen remains pending.

## Grouped FP8 full-target screen: faster, but repeatability gate failed

`records/target-dense-grouped-source.json` completed with REPLAY_DIFF. On the
57/55-token teacher-forced prompts, warmed grouped prefill measured 4.113/4.066
TPS versus final native 3.095/3.083 TPS (about 33%/32% faster). Later decode
remained about 1.60 TPS. Cold first-reference timings are not a fair speed
comparison: they loaded 4146/974 experts; the warmed grouped runs loaded 1/0
and final references loaded zero. All ten greedy decisions matched across modes.

This is not numerical acceptance. The candidate changed code-prompt probability
mass (mean TV 0.0285, KL 0.00719); counting TV was 1.50e-6 with saturated winners.
Within-candidate repeats also drifted, and the counting native-reference repeat
drifted too. That prevents attributing every difference to grouped dots, but
cross-mode error is larger than the observed within-mode differences. Preserve
the failed gate and do not promote or call this a quality pass.

A follow-up uses `--stable-blas`: deterministic/full-accumulation BLAS flags
scoped around both reference and candidate runs, retaining the original model
control operators rather than enabling the known problematic replacement
control profile. This isolates whether global BLAS selection explains replay
drift. It is running with per-run checkpoints and the 600-second cap;
`records/target-dense-grouped-stable.json` remains pending. No runtime default
is changed by this test flag.

Review also added conservative charge for a possible whole-input copy when
reshaping noncontiguous tensors. The expanded GPU cache test passes exact
noncontiguous output, workspace admission/fallback, slicing, flag restoration
and reclamation (`records/grouped-dense-cache-noncontiguous.json`). All 17 core
groups pass. This accounting edit was not loaded by the earlier source screen;
the follow-up includes it.

## Usage-driven native promotion policy primitive

`NativePromotions` selects compact expert versions from request-local retention
rankings and asks the existing asynchronous transition manager to stage native
FP4 replacements. It never selects a downgrade or publishes precision itself.
The transition manager now supports `require_resident=True`, using an atomic
resident-only source lease instead of synchronously loading a missing old
version. A cold compact source is skipped. Existing old/new lease ownership,
GPU-completion waits and allowed-boundary publication remain in the transition
manager; pause and queue limits stop selection.

Two CPU policy tests cover upward-only selection, pause, pending deduplication,
no manifest mutation and cold-source skipping. A fourth pool CPU test verifies
resident-only acquisition pins/releases without allocation, eviction or a load.
All 18 CTest groups pass. This primitive is not yet connected to runtime accepted
boundaries or qualified with real compact/native transitions. It does not solve
automatic quality-approved downgrade selection or establish a speed gain.

The consistent-BLAS grouped FP8 screen is still running. Its diagnostic checkpoint
has completed the first native and candidate runs; incomplete/cold comparisons
are not acceptance and no new speed claim is made.

## Accepted-boundary native promotion integration

`TargetRuntime(native_promotions=True)` now connects retention rankings to
asynchronous native staging after accepted forwards and explicit commits. It
requires retention and a sidecar store. Selection is limited to the existing
memory-budgeted hot-set capacity; it does not blindly promote every observed
compact expert. It skips cold source allocations, respects paused/full transition
queues, and applies per-expert retry cooldowns after staging or immediate errors.
Background admission failures are counted rather than failing successful model
work. All-native manifests return without scoring promotion candidates. HTTP
backend metrics expose staging counts when configured. Defaults remain disabled.

Three CPU promotion tests and all 18 core groups pass, including background
failure/cooldown behavior. A real full-model one-expert test is queued behind
the active BLAS comparison: it manually installs the existing compact fixture,
checks actual routing, requires automatic native staging from accepted usage,
then verifies deferred publication and exact native replay. This tests upgrade
mechanics, not quality authorization for installing that compact fixture. Process timestamps show the
queued process started eight seconds before the final hot-set-capacity edit, so
its result will qualify the preceding integration only. The capacity limit needs
a separate check against the final source. Real runtime promotion remains pending.

## Consistent BLAS flags did not repair replay

`records/target-dense-grouped-stable.json` completed REPLAY_DIFF. Both reference
and candidate used scoped deterministic/full-accumulation BLAS with original
control operators. Warmed prefill was 3.811/3.837 TPS versus final native
2.944/2.956 TPS; every vendor run recorded 610 candidate calls. Counting
candidate/native repeats still drifted; code candidate repeated exactly but its
native repeat did not. Code cross-mode mean TV is 0.0319. The source-control
reference itself is not stable under these conditions, and BLAS flags alone
are not the explanation. This remains a failed numerical gate, not a promotion.

`tools/diagnose_grouped_fp8.py` is now queued/running under the GPU lock. It
compares native/grouped projections on identical actual inputs in a single
forward and always returns native outputs. It records module names, shapes,
nonmatching element counts, finite checks and errors. Doubled work and diagnostic
synchronization prohibit TPS claims. This should separate per-projection
numerical differences from downstream state/control divergence. Its result is
pending in `records/grouped-fp8-same-inputs.json`.

## First automatic native-upgrade lifecycle check passes

`records/target-auto-native-promotion.json` passes the prior integration version:
one deliberately installed compact expert actually routed, accepted usage
started native staging automatically, the manifest remained compact before its
allowed publication boundary, frozen native replay stayed exact, and final
published native logits matched the baseline at epoch two. The fixture's compact
logit error is large and is not approved for normal serving. This is an upgrade
mechanics test only, with resets between replay cases; it does not prove
uninterrupted-sequence quality or useful performance. The process started before
the last hot-set-capacity edit, as noted above; final-source qualification is
still required.

## Identical-input FP8 comparison and final bounded promotion qualification

`records/grouped-fp8-same-inputs.json` completed. The 290 NativeLinear FP8
projections compared on identical real inputs contain 113315840 output values;
84 values differ across 63 projections, all finite. The largest per-projection
NMSE is 1.80e-10. This is a tiny local discrepancy, despite larger final-logit
changes in the paired target screen. This instrumentation covers NativeLinear
forward calls, not the separate grouped-attention range path (320 more calls in
the paired screen), so do not generalize it to every FP8 operation.

A native-baseline / probe-returning-native / native-repeat diagnostic is running
with block-output snapshots (bounded to 256 MiB CPU payload) to find the first
block divergence without substituting candidate outputs. Its synchronization,
CPU snapshots and doubled projection work invalidate throughput comparisons.
`records/grouped-fp8-native-replay.json` remains pending.

`records/target-auto-native-promotion-bounded.json` passes on the final
hot-set-limited runtime source: actual compact routing, automatic native staging,
deferred publication, frozen replay and exact promoted native logits. A fourth
CPU promotion-policy case now verifies capacity zero/one excludes a lower-ranked
compact expert and capacity two admits it. All 18 CTest groups pass. These tests
still do not approve compact quality, test uninterrupted long-sequence drift,
or establish an automatic downgrade/memory-allocation policy.

## Promotion publication remaps retention before new work

Runtime precision polling now remaps soft retention hints immediately after a
published transition, before an ordinary forward or a new verification snapshot.
Previously hints could favor the obsolete compact identity for an entire
forward, allowing the newly loaded native allocation to be evicted before use.
The remap does not observe provisional routes or stage new promotions. Eleven
serving component tests pass, including published/failed/no-retention cases.
The new hook needs real-model requalification; defaults remain unchanged.

The first block replay diagnostic failed before collecting useful evidence:
source transformer blocks return `(hidden, mixing_state)`, while the hook
expected a Tensor. Its failure log is preserved as
`records/grouped-fp8-native-replay-tuple-failure.stderr`. The corrected hook
records both tensor slots and is running within the 600-second cap. No replay
finding is inferred from the failed attempt or pending output.

## Native-output replay localizes the first drift to layer 36

The corrected diagnostic completed (`records/grouped-fp8-native-replay.json`).
All candidate projection outputs were discarded. Baseline and probe/native-repeat
agree through layer 35. The first difference is two BF16 hidden values at layer
36 (maximum absolute difference 16); layer 37 adds three mixing-state differences,
and layer 38 amplifies the change across many hidden values. Probe-returning-
native and subsequent native-repeat logits match one another (both differ from
the first baseline by logit NMSE 0.0001919). This narrows the target to layer-36
control/state replay; it does not prove a cause or implicate substituted FP8
outputs, since none were used. The probe still covers only the NativeLinear path.

The first pre-use native-retention test had an invalid assumption: it reset the
request before asserting an old request's hot hint remained. Reset intentionally
removes that ownership. The failure log is retained as
`records/target-native-promotion-hints-test-failure.stderr`. The corrected test
keeps the active accepted request, waits for staging, then opens a new public
verification transaction. It requires native publication/hint remapping before
the new snapshot, and still checks frozen/native replay afterward. This version
is running; the earlier failed assertion is not evidence against runtime remapping.

The corrected active-request promotion-hint test passes on the current source
(`records/target-native-promotion-hints.json`): native publication remaps hints
before the next verification snapshot, obsolete compact identity is absent,
and frozen/native replay still matches. This qualifies the remap mechanism;
automatic compact quality selection and uninterrupted-sequence quality remain
unproven.

## Layer-36 first divergence is inside MoE, not HC arithmetic

`records/layer36-native-control-replay.json` captures both inputs and outputs of
layer-36 HC methods, normalization, attention and FFN across baseline/probe/native
repeat. Attention and HC intermediates agree until the MoE result. The first
changed node is `ffn:0:output:0`: 28 BF16 values differ, max absolute error 4.
That then changes 11 HC-post outputs (max 64). Probe-returning-native and native
repeat again have identical logits to one another. The exact changed counts
vary with instrumentation, so these are localization observations, not a fixed
error bound.

The saved `cache/layer36-native-controls.pt` supports a standalone replay with
no model/expert loading. `records/layer36-control-component.json` completed 60
HC evaluations: both HC-mixing calls, pre-collapse and post-expansion, five
repeats each under default and stable BLAS flags. Every captured output and
repeat matched exactly. Actual norm epsilon and HC settings come from the
released inference/config.json (including norm_eps 1e-20), not guessed defaults.

The next capture adds the router and shared-expert outputs, plus router weights
and actual routing configuration to a new bounded case. Its full-model trace
and model-free component replay are queued/running under the shared lock, each
with a 600-second cap. `records/layer36-native-gate-replay.json` and
`records/layer36-gate-component.json` are pending. No router/kernel replacement
is justified until that evidence is inspected.

## Fixed-score router test proves unstable top-k selection

`records/layer36-native-gate-replay.json` localizes changes to router weights and
indices; shared-expert outputs remain fixed. The model-free source router also
changes indices under default and stable BLAS flags
(`records/layer36-gate-component.json`). `tools/probe_router_ties.py` then holds
the actual score tensor fixed: over 20 calls, ROCm topk changes selected sets,
while repeated source projections and stable sorts have zero differing values.
The captured case has one cutoff-tied row. See `records/layer36-router-ties.json`.
This is a direct cause for this source routing instability, not evidence that
every other numerical discrepancy has the same cause.

NativeGate now optionally retains the original F32 projection and Torch sum
normalization while using stable descending expert ranking (expert ID breaks
ties). The old native projection/pairwise profile is unchanged by default.
`TargetRuntime(stable_routing=True)` uses this minimal path for main/MTP gates
without replacing RMS or HC operators. It is opt-in and not compiled-qualified.
The actual captured router passes 20 exact stable repeats, and outside cutoff
ties both selected sets and aligned weights match the captured source exactly
(`records/source-stable-gate-component.json`). This specifies tie semantics;
it is not a broad model-quality certificate.

All 18 core groups pass. A new paired grouped-FP8 screen is running with source
control math plus stable routing, under the 600-second cap and per-run progress
checkpoints. `records/target-dense-stable-router.json` is pending. This should
separate genuine grouped-projection changes from the now-localized routing
repeatability defect. Runtime defaults and manual HTTP flags remain unchanged.

## Factual/MTP check queued for minimal stable routing

`tests/check_serving_mtp.py --stable-routing --source-math --plain-capitals` now
checks actual reference answers (`Paris.` and `Tokyo.`, ignoring EOS formatting)
in addition to target-versus-MTP token agreement. Previously a mutually wrong
answer could pass adapter equivalence, as the historical controlled-profile
Tokyo result demonstrates. The new real-model check is queued behind the active
paired screen and capped at 600 seconds after acquiring the shared lock.
`records/stable-router-capitals-mtp.json` is pending; no factual pass is claimed.

The first completed long-prompt paired case with minimal stable routing repeats
bit-for-bit within both modes. Warmed grouped/native prefill is about 4.15/3.12
TPS in this partial case; the second case is still running. Do not treat partial
checkpoints as full quality acceptance or general throughput results.

## Minimal stable routing repairs paired-screen repeatability

`records/target-dense-stable-router.json` completed SCREEN_COMPLETE: all native
and candidate repeats are bit-exact for both 57/55-token prompts. Every vendor
run executes the candidate. Warm grouped prefill is 4.152/4.132 TPS versus final
native 3.115/3.090 TPS (about 33%/34% faster). Cold first runs still include many
expert loads and must not be used as the speed comparison. Decode is unchanged
by the prefill-only selection. All ten teacher-forced greedy choices match.

Repeatability is not cross-mode equality or a broad quality pass. Counting mean
TV is 1.55e-6; code mean TV is 0.0299. The source topk defect was a separate
repeatability issue, now isolated by the minimal source-projection tie policy.
Grouped FP8 numerical changes still need wider quality and context coverage.
No fast-mode default is promoted from this screen.

The manual launcher now exposes `--stable-routing` separately from native control
math, with early compiled-mode rejection. HTTP backend metrics distinguish
stable ties, source/native projection and source/pairwise normalization. Twelve
serving component tests pass, including profile reporting; launcher help passes.
The actual short factual/MTP check is running after the paired job and remains
pending. No automatic startup or default change is added.

The minimal stable-routing factual/MTP adapter check passes
(`records/stable-router-capitals-mtp.json`): reference answers are Paris and
Tokyo, and two interleaved MTP requests reproduce the same token sequences.
This avoids the historical controlled-profile Tokyo regression in this small
screen. It does not qualify broad factual quality, large contexts, actual HTTP
with the new flag, or fast grouped FP8 plus MTP together.

## Combined native-format prefill and memory-budget experiments started

The paired target screen now optionally enables grouped FP4 expert prefill along
with grouped FP8 dense prefill. Reference runs explicitly disable expert admission;
per-run counters require both candidates to execute and zero expert candidate
calls in native reference runs. Source storage/activation formats and native
decode remain unchanged. The combined 12 GiB-cache experiment is running with
stable source routing, per-run checkpoints and a 600-second limit. Its first
candidate prefill executes 1998 expert projections; incomplete timing/quality
comparisons are not acceptance.

The MTP adapter test also has a combined-prefill option and longer prompts that
actually activate dense dispatch (the old 16–18-token prompts would not). It
requires recorded dense/expert calls and compares target against interleaved MTP
outputs. That test is queued, not passed yet.

Existing dense-only counters show the 12 GiB derived cache rebuilds all 330
matrices on every prefill: builds increase by 330 each candidate run while the
280 hits are local reuse within that run. A 1 GiB combined paired experiment is
queued to test whether the same local reuse/performance can be retained while
freeing about 11 GiB for other memory needs. Each queued GPU process starts its
own 600-second limit after lock acquisition. Results are pending in
`records/target-combined-grouped.json`, `records/combined-grouped-mtp.json` and
`records/target-combined-1g.json`. All 18 core groups pass. No runtime defaults
or serving flags are changed by these experiments.

## Combined grouped prefill screen completes

`records/target-combined-grouped.json` completed SCREEN_COMPLETE. All repeats
within each mode are bit-exact; native references execute zero expert candidate
calls and candidate prefixes execute 1998/1983 expert projections. Warm combined
prefill is 4.526/4.425 TPS versus final native 3.084/3.080 TPS (about 47%/44%
faster). All ten greedy choices match. Reported cross-mode distribution metrics
match the earlier dense-only screen, including code mean TV 0.0299; this screen
finds no additional distribution error from grouped FP4 expert acceleration.
Raw logits were not saved across experiments, so identical reported metrics are
not a cross-experiment bit-equality certificate. Broader quality remains open.

Combined MTP and 1 GiB dense-cache comparisons are still pending. Do not infer
their correctness or memory/performance outcome from the completed 12 GiB case.

## Idle evaluation results remain inspectable

IdleCalibration retains its latest full evaluation and 16 recent summaries even
when status subsequently returns to idle/paused. The manually configured backend
also writes the latest full report atomically to
`<idle-quantization-dir>/idle-latest-evaluation.json`, with file/directory fsync.
This fixed latest-file path bounds disk growth; recent history is in memory and
is not a persistent audit log. Reports contain the existing metadata/error
statistics and hashes, not raw input vectors. Rejected nonfinite values are
represented explicitly as strings so metrics/report JSON stays valid; rejection
and publication authorization are unchanged.

A CPU integration test verifies evaluation visibility after another idle poll,
atomic file contents/temporary cleanup and nonfinite rejection serialization.
All 18 core groups pass. This does not authorize a compact candidate or add
automatic downgrade policy; the tested FP2S quality gate still rejects it.

## Combined MTP adapter passes; smaller cache is running

`records/combined-grouped-mtp.json` passes two interleaved longer-prompt requests
with target/MTP token equivalence and actual dense/expert grouped calls. This
qualifies the short adapter combination, not HTTP transport, broad quality or
sustained MTP throughput. The 1 GiB paired experiment has acquired the lock and
is running; its memory/performance outcome remains pending.

## Separate rocWMMA packed-FP4 decode feasibility probe

`experiments/fp4_wmma.hip` compiles successfully against the existing local
rocWMMA checkout at revision 48b7db12a9ade97f0b7ab2ff9321ba0cbb4e5b77. It uses
small LDS tiles to unpack source E2M1 weights, broadcasts raw E4M3 activations
through BF16 matrix primitives, and applies native per-group scaling/FMA order.
It does not retain expanded expert matrices. Within-group association differs,
so correctness and model fidelity cannot be inferred from matching formats.

The standalone probe has its own `build/libds41_fp4_wmma_probe.so`; the production
FFI library and serving dispatch remain untouched. A synthetic exact-ones gate
and realistic-dimension GPU-event comparison are queued behind the cache test,
with a 600-second cap. Build stdout/stderr are recorded; no GPU speed or quality
claim is available yet. See `experiments/README.md` for reproduction commands.

## 1 GiB combined cache preserves the measured result

`records/target-combined-1g.json` completed SCREEN_COMPLETE with exact repeats in
every mode and matching greedy choices. Warm candidate prefill is 4.577/4.493
TPS versus final native 3.094/3.092 TPS. Cross-mode quality metrics match the
12 GiB combined screen exactly; this does not prove raw logits equality across
separate experiments. Each candidate run still builds 330 matrices and records
280 local hits, while resident derived payload is 1042808832 bytes under the
1073741824-byte budget. This releases 11 GiB of configured cache capacity without
an observed speed penalty here; it is not a measured RSS guarantee.

The manual launcher now exposes opt-in grouped dense prefill with a default
1 GiB derived-cache limit, requiring stable routing and rejecting compiled mode.
The HTTP client test can require actual dense calls and source/stable router
metrics and uses longer prompts when doing so. Launcher help passes. Combined
HTTP with these new flags remains pending; serving defaults remain unchanged.

## rocWMMA decode probes: mixed results, no serving integration

The initial synthetic probe completed with finite/small-error outputs but
single-row gate/up and down speedups only 0.30x/0.50x. A packed-word load and
integer BF16-decode variant improves those to about 0.76x/1.47x; three-row down
projection reaches 2.90x. Repacking unchanged source nibble bytes into contiguous
tiles does not repair single-row gate/up (about 0.70x); down is about 1.35x.
Actual large-matrix packing GPU work costs about 0.10 ms and is excluded from
steady-state projection timings. First tiny-case packing includes initialization
and must not be used as a bandwidth estimate.

All variants pass exact ones and finite/NMSE component checks; gate/up can differ
in one BF16 value from native due to within-group association. The complete
single-row FFN would not improve by selecting the WMMA path everywhere, so no
runtime dispatch is added. These are three tested structural variants, not proof
that matrix hardware or all WMMA algorithms are unsuitable. Build/probe evidence
is in `records/fp4-wmma-{component,packed-component,repacked-component}.json`
and adjacent build logs. The next decode work must address the serial per-group
work more directly rather than promoting this mixed component result.

A manual localhost HTTP smoke ran with stable routing, both grouped
prefill paths, a 1 GiB dense cache, MTP, retention, sampling and idle configuration.
The client requires actual dense/expert candidate calls, correct source/stable
router metrics, concurrent-stream equivalence and post-disconnect cleanup. Server
and client were each limited to 600 seconds. The client failed with a 120-second
OpenAI request read timeout during concurrent chat generation. The server was
explicitly stopped cleanly after collecting final metrics. No combined HTTP
acceptance is claimed. Final metrics show both grouped candidates ran, 46 MTP
drafts were accepted, and request leases/events/sample transactions were retired;
that cleanup evidence does not establish concurrent response equivalence. Dense
sampling here is for capture coverage, not a production-throughput setting.
See `records/http-combined-1g-live.stderr`, server logs and
`records/http-combined-1g-final-metrics.json`. The empty live JSON is not a pass.

### Exact integer-dot decode component candidate

A new standalone finite FP8/FP4 projection decomposes unchanged FP8 activation
codes into three signed seven-bit limbs, combines four exact products through
hardware signed dot4, then retains the native remaining FP32 reduction tree and
scaled group order. CPU 32,768-group arithmetic and GPU instruction checks pass.
Six GPU projection cases match native BF16 outputs bitwise. At expert dimensions,
including preparation, single-row gate/up is about 1.36x and down about 1.81x
faster than the ordinary native call; three-row cases about 1.82x/1.89x. Existing
subgroup and FP16 dot2 alternatives also lose at these dimensions. Timings are
one synthetic run and not end-to-end TPS. Nonfinite inputs, complete FFNs and
model replay are not qualified, and no serving dispatch is enabled. Details and
reproduction commands are in `experiments/README.md`; evidence is
`records/fp4-integer-component.json`. Production FFI was not rebuilt.

The next complete-FFN check passes for actual layer-36 expert 76. Captured routed
inputs (nine distinct rows, repeated at 32) and random BF16 inputs match native
outputs and repeats bitwise at 1/3/9/32 rows. Captured complete-FFN wall-time
speedups are 1.60x/1.86x/1.86x/1.92x including quantization, temporary allocation,
SwiGLU and routing; random cases range 1.67x–1.98x. This is still one expert, not
model throughput. Evidence: `records/fp4-integer-ffn.json`.

The 600-second-capped short source-model replay passes with a test-local adapter
and stable routing: all six output positions have identical logits in A/B/B/A.
After the cold first reference, both candidates and the final reference incur
zero expert loads. Candidate decode is 1.863/1.871 TPS versus warm reference
1.620 TPS (about 15% faster); ten-token prefill is 3.455/3.491 TPS versus 2.770
TPS (about 25% faster). The cold reference is excluded from this comparison.
This is a short single-stream source-format target test, not sustained TPS,
MTP, HTTP, mixed-tier or good-throughput acceptance. Evidence:
`records/fp4-integer-target.jsonl`. The process exited successfully and released
its runtime. The candidate still has no production dispatch option.

### Opt-in integer FP4 integration under qualification

The candidate now has a separate `integer-fp4` CMake target and explicit
`fp4_integer` native profile, accepted by the manual launcher. Defaults remain
reference. The profile retains ordinary input validation and stream ownership,
caps temporary integer limbs at 16 MiB, and falls back above that bound or for
unaligned packed-weight storage. Existing compiled-region restrictions apply.
Production native FFI was not rebuilt or replaced.

All FP8 encodings paired with all FP4 nibbles pass bitwise, including NaNs,
signed zeros and an extreme-scale case; the strict production-library build
also passes all eight component cases. Real NativeOps dispatch passes both
expert shapes and a >16 MiB fallback; invalid requests are rejected before
dispatch and switching back to reference is exact. The later unaligned-storage
fallback test also passes bitwise (`records/integer-fp4-dispatch-alignment.json`).
All 18 CTest groups pass.
See `records/integer-fp4-{strict-component,dispatch}.json` and CTest/build logs.
Integrated source-model A/B/B/A passes all six logits bitwise. Both candidate
runs and the final reference incur zero expert loads; candidate decode is
1.852/1.851 versus reference 1.616 TPS, and ten-token prefill 3.401/3.453 versus
2.763 TPS. These reproduce the earlier short target result through the actual
runtime profile, not a replacement test-local kernel. Evidence:
`records/integer-fp4-runtime-target.jsonl`. The MTP adapter check also passes:
two interleaved factual completions exactly match target-only decoding, including
Paris/Tokyo answers and EOS. No pending or remaining output is left. This is a
short adapter correctness test, not representative MTP TPS or HTTP acceptance.
Evidence: `records/integer-fp4-mtp.json`. All jobs exited successfully. Concurrent
HTTP, combined grouped-prefill execution and longer contexts still need their
own profile qualification.

### Integrated HTTP diagnostic and foreground admission fix

The manual integer-profile server ran with MTP, both grouped prefill
paths, a 1 GiB dense cache, retention and sampling every 16 observations. The
HTTP client now logs phase/request durations and checks the advertised native
kernel profile. HTTP backend metrics expose that profile; calibration reports
also fingerprint the selected kernel and separate integer library. Existing
HTTP protocol tests (9) and serving tests (12) pass.

The real client has passed factual JSON/SSE completions and chat. Its first
longer sequential chat completed in 112.96 seconds, close to the unchanged
120-second client read timeout. At the subsequent snapshot, the process had
read 85,745,881,088 bytes from storage since startup (not a per-request count),
and the expert pool reported 5,294 loads, 99,530,588,160 resident payload bytes
and no evictions. A loader thread was observed in `folio_wait_bit_common`.
This establishes substantial storage activity, not its exact fraction of request
latency. The second sequential reference completed in 65.13 seconds, then the
concurrent comparison began. The run was intentionally stopped after finding
the policy defect below; no combined HTTP pass is claimed. The client was
terminated and the server shut down cleanly within their 600-second caps.
Evidence: `records/integer-http-live.stderr`,
`records/integer-http-mid-metrics.json` and `records/integer-http-process-io.txt`.

The live snapshot `records/integer-http-prefixed-policy-metrics.json` proves
that IO-only pressure disabled foreground dense GEMM: request admission was
allowed and memory pressure false, but the dense cache had admission false,
zero candidate calls/builds and 11,758 fallbacks. This run did not exercise the
requested dense-prefill configuration. The controller now admits foreground
dense compute using `allow_admission && !pressured`, matching expert projection;
background quantization, precision transitions and prefetch still pause under
IO contention. The injected real-allocation regression verifies foreground
dense execution under IO-only pressure, while memory pressure and missing
telemetry still disable/reclaim it. The final probe passes and includes the
IO snapshot in `records/dense-io-pressure-controller.json`. Whole-model HTTP
with the fix is now running under the same flags and separate 600-second
server/client caps. The client requires actual dense/expert candidate calls
and concurrent equivalence; no pass is claimed yet. Current logs use the
`records/integer-http-fixed-` prefix. Stop the server after the client finishes.

### Fair idle expert monitoring

Idle candidate scans now resume after the last selected expert and wrap through
the current bounded sample-key set. Previously, sorted scans restarted at layer
zero; when jobs or foreground gaps exceeded the retry interval, early layers
could become eligible again before later layers were ever examined. The cursor
is advisory and survives sample eviction; all coverage, cooldown, foreground
cancellation and pressure checks remain in force. No precision is published by
this change. Six idle-controller tests pass, including long-gap fairness and
eviction of the cursor's sample key. Evidence: `records/idle-fairness-unit.stderr`.
The already-running HTTP process predates this idle-controller change.

The fixed HTTP run's early snapshot confirms IO-only pressure with foreground
dense-cache admission true, whereas the prior run had admission false. The
longer prompt must still prove actual GEMM execution. Snapshot:
`records/integer-http-fixed-mid-metrics.json`.

### Persistent per-expert idle quality observations

Configured idle reporting now also writes the latest full report for each
evaluated expert to `idle-evaluations/main-LAYER-EXPERT.json` beside the global
latest report. Previously only that global file and 16 in-memory summaries
survived, so another evaluation could erase the only durable observation for
an earlier expert. Each file is atomically replaced and fsynced; filenames are
restricted to the 40x384 main-model expert universe. Candidate, source and
runtime fingerprints remain in the report payload. These observations are not
automatically loaded as publication authorization. They contain no raw samples
and do not form a growing historical list. Eight idle-controller tests pass,
including per-expert replacement, restart persistence and invalid-key rejection.
Evidence: `records/idle-per-expert-reports-unit.stderr`. The running HTTP process
predates this reporting change and cannot qualify these new writes.

### Fixed HTTP path execution and owner diagnostics

The first longer request in the fixed run completed in 108.77 seconds. Its
subsequent metrics prove 610 dense candidate calls, 330 builds and 280 hits,
with 1,042,808,832 resident bytes inside the 1 GiB budget despite IO pressure.
This verifies the foreground-admission fix executes the intended path. The
timing remains poor and is not a controlled speedup comparison with the older
run. Evidence: `records/integer-http-fixed-gemm-metrics.json`. The second
reference/concurrent portion remains active under its existing cap.

The manual launcher now offers `--owner-stack-seconds N` (zero/default off,
1..600 enabled) for future diagnosis without model changes or root tracing.
A separate thread samples at most 32 Python file/line/function entries from the
model owner and emits JSON to stderr. It does not read tensor values or enqueue
GPU work. These snapshots are advisory, not a GPU runtime profile. Two tests
cover a blocked owner, bounded metadata, absent finished threads, prompt sampler
shutdown even with a 600-second interval and invalid intervals. Evidence:
`records/owner-stack-unit.stderr`. The running server predates this option.

### Combined integer-profile HTTP pass; bounded IO lookahead

The fixed run finishes PASS (`records/integer-http-fixed-live.json`). Standard
OpenAI JSON/SSE completion/chat, two concurrent responses matching sequential
references, disconnect cleanup and adaptive staging cleanup all pass. Peak
contexts are three (base plus two requests); admission retries are zero.
Metrics prove 2,440 dense and 8,436 expert grouped calls, with 1,395 committed
samples and no remaining sample transactions/reservations. Concurrent long
requests took 71.49/73.64 seconds; sequential references 108.77/57.14 seconds.
These cold/mixed-working-set observations are not controlled TPS comparisons or
good-latency acceptance. Idle calibration stayed paused for pressure; no actual
idle tuning or quality-approved tier changes are established. The server was
explicitly stopped and exited cleanly. Adjacent logs/final metrics are saved.
This server predates the later idle fairness/reporting changes and the following
prefetch change.

Known-route prefetch now has an effective window separate from its configured
maximum. IO-only pressure permits at most two outstanding expert prefetches,
while memory pressure, recovery holds and missing telemetry still disable them.
These are experts already selected by the current routed layer; idle work and
precision transitions remain paused for IO contention. Quiet operation restores
the configured window. Shrinking a window cancels/closes excess pending loads;
invalid windows are rejected. The real-allocation controller probe passes IO
window bounds, shrinking five pending loads to two, restoration, and existing
memory/telemetry safeguards. Evidence:
`records/bounded-io-prefetch-controller.json`. This is safety/behavior evidence,
not a measured throughput improvement or whole-model qualification of the new
window policy.

The eight-expert lookahead component passes: all outputs match bitwise, each
fresh CPU/GPU cache run performs eight loads and five GPU evictions, and the
two-slot window remains bounded. After two warmups, A/B/B/A measures about
2.19x wall speedup with lookahead. All measured physical read counters are zero:
these are warm OS pages, not an NVMe throughput measurement or model TPS.
Evidence: `records/expert-lookahead-component.json`. A fresh capped full HTTP
qualification will exercise the updated controller and capture owner stacks;
no whole-model improvement is claimed from the component result.

### Combining existing native kernel optimizations (pending qualification)

An explicit `fp4_integer_fp8_tiled` profile now selects integer FP4 experts and
the existing exact tiled FP8 projection where its original width limits permit.
Previously these were mutually exclusive profiles, despite acting on different
weight formats. Existing profile meanings/defaults are unchanged; compiled
regions remain disallowed. Calibration fingerprints include the integer library
for the combined profile. No native libraries were rebuilt. Dispatch validation
and a short model replay can select the new profile; the GPU dispatch check is
queued behind the active lookahead HTTP run. It has not passed qualification or
demonstrated an additive speedup yet. The running server still uses `fp4_integer`.

Early owner-stack samples from that server include startup checkpoint reads and
an expert acquisition waiting in `ds41_store.result/_call`. These are sparse
Python snapshots, not a time-fraction profile, but confirm the diagnostic can
distinguish source reads from projection work. Full run results remain pending.

Inspection identifies six blocking copies per source expert upload in
`GpuExpertPool.acquire_version` / `TensorSlice.tensor`. A random-data component
probe now compares these with nonblocking copies followed by one completion
wait, retaining every CPU source until that wait. It uses actual six-part
dimensions, byte checks and A/B/B/A wall timings; it is queued behind the active
HTTP run and combined-profile dispatch check. No runtime copy semantics have
changed, and no performance result is claimed. Native-owner lifetime handling
would require separate qualification before any integration.

The lookahead HTTP run has completed its sequential references in 65.55 and
43.05 seconds; concurrent equivalence is still pending. Its live snapshot
proves the two-slot policy is active under IO-only pressure, with 6,597 expert
loads, no CPU loader failures and 1,220 dense GEMM calls so far. The first twelve
15-second owner snapshots most often end in native-store calls (seven), with
three ending in routed expert forward, one HC Sinkhorn and one tensor upload.
Startup is included and these counts do not establish latency fractions.
Evidence: `records/lookahead-http-mid-metrics.json` and
`records/lookahead-owner-summary.json` (explicitly partial). GPU dispatch and
upload probes remain queued behind this confirmed live server.

### Lookahead HTTP and queued component results

The lookahead HTTP run completes PASS, including two-stream exact response
equivalence and disconnect/resource cleanup. It executes 2,440 dense GEMM and
8,436 expert GEMM calls, peaks at three contexts, has zero admission retries and
ends with zero staged transactions/bytes. Sequential long requests took
65.55/43.05 seconds; concurrent requests 62.44/64.60 seconds. Cache conditions
were uncontrolled between runs, so this is not a causal speedup measurement.
The mid-run snapshot proves IO pressure used the two-slot window; at the end,
quiet operation restored eight. Idle reports no eligible samples, not successful
calibration. The server stopped cleanly. Evidence: `records/lookahead-http-live.json`
and adjacent phase/server/final-metrics logs. Source at server launch predates
the new combined native profile.

The combined native profile's dispatch check passes exact FP4 and FP8 outputs,
workspace/unaligned fallbacks, invalid-request rejection and reset to reference
(`records/combined-native-dispatch.json`). Its short model replay is now running
under the 600-second cap, so model-level correctness and additive TPS benefit
remain unproven.

The source-shape upload probe passes byte checks but gives no useful speedup:
blocking 0.415/0.421 ms per expert versus nonblocking 0.412/0.432 ms, aggregate
0.990x. Runtime copy semantics remain unchanged; native-owner lifetime changes
are unnecessary for this tested hypothesis. This is allocation/copy/completion
timing only, not native-store reads or disk bandwidth. Evidence:
`records/expert-upload-component.json`.

### Combined native target replay and parallel-group experiment

The `fp4_integer_fp8_tiled` runtime profile passes short A/B/B/A replay with
identical logits at all six output positions. Both candidate runs and the final
reference have zero expert loads. Warm decode is 1.959/1.966 versus 1.610 TPS
(about 22% improvement); ten-token prefill 3.743/3.802 versus 2.745 TPS. This is
short target-only evidence, not MTP/HTTP, long-context or good-throughput
acceptance. Existing FP4-only profile results are from a different run, so the
increment over that profile is not a controlled paired measurement. Evidence:
`records/combined-native-target.jsonl`. The process exited successfully.

A standalone kernel variant computes two or four K32 groups concurrently while
retaining ascending scaled FP32 FMAs. Both pass all eight exact component cases,
including NaNs/extreme scales/tails. Paired serial/candidate/candidate/serial
timings include activation preparation. At single-row expert dimensions, four
groups achieve only 0.877x gate/up and 0.708x down versus the current integer
kernel; two groups 1.089x gate/up but 0.875x down. Three-row cases also regress.
No general dispatch change is justified, and no full model reload was needed to
reach that decision. These results reject the tested layouts, not all possible
parallel-group designs. Evidence: `records/integer-parallel{2,4}-component.json`,
with adjacent build logs. Production libraries and default profiles remain
unchanged by this experiment.

### Per-layer coverage in retention preferences

Accepted-route retention now reserves one preference slot per observed layer
before filling the rest by the existing request/phase-balanced popularity score.
When capacity cannot cover all observed layers, the stronger layer winners take
priority. `min_per_layer=0` restores the earlier global policy; larger bounded
floors use rounds so every layer gets its first slot before second slots.
This is soft preferred-set coverage, not hard GPU residency reservations: lease,
event, memory-budget eviction and precision publication rules are unchanged.
It does not complete quality-weighted tier allocation. Seven retention tests
pass, including a dominant layer excluding a rare layer under the old policy,
tiny/zero capacities, multiple floor rounds and input validation. Evidence:
`records/layer-retention-floor-unit.stderr`. No throughput gain is claimed.

### Existing low-tier codecs: small real-weight reconstruction screen

The vendored ROCmFP snapshot has no FP1 codec. Instead of creating a new one
without evidence, a small CPU screen reuses existing ggml IQ1/IQ2 encoders and
decoders from the installed ggml-base library, identified by binary hash. It
compares the first eight rows of all three matrices for experts (0,0), (36,76)
and (39,383), decoded from the official FP4 source, with uniform importance.

| Codec | Bits/weight including metadata | Mean weight NMSE across nine slices |
| --- | ---: | ---: |
| IQ1_S | 1.5625 | 0.2414 |
| IQ1_M | 1.75 | 0.2078 |
| IQ2_XXS | 2.0625 | 0.1243 |
| IQ2_XS | 2.3125 | 0.0953 |
| ROCmFP2S | 2.5 | 0.0925 |
| IQ2_S | 2.5625 | 0.0689 |

IQ2_S merits a complete-FFN/calibrated-input comparison: its reconstruction NMSE
is lower than FP2S in these slices for a small metadata cost. IQ2_XS gives similar
error at fewer bits. The smaller IQ1 formats have substantially higher error in
this uniform screen. These are not token disagreement rates, held-out expert
NMSE, representative model quality or a basis for automatic publication. They
do not reject every possible activation-aware use of IQ1. No serving codec or
acceptance limit changed. Evidence: `records/low-tier-codec-expanded-screen.json`;
the initial IQ1-only screen is also retained. All CPU jobs exited successfully.

### Complete expert low-tier screen and projection ablations

Existing IQ2 encoders are now tested on complete layer-36 expert 76, using four
captured routed rows for importance and five disjoint rows for evaluation. Native
FP8 activation quantization and BF16 projection/hidden boundaries are retained.
Decoded F32 matrix products provide an offline quantization-quality oracle;
the decoded-native control matches native expert output exactly in this case.
This is not a native IQ GPU kernel or a server format change.

| Codec | Expert payload bytes | Uniform full-FFN NMSE | Fitted full-FFN NMSE |
| --- | ---: | ---: | ---: |
| ROCmFP2S | 11,059,200 | 0.2274 | 0.2242 |
| IQ2_XS | 10,229,760 | 0.2698 | 0.2624 |
| IQ2_S | 11,335,680 | 0.1809 | 0.1899 |

IQ2_S improves this case versus FP2S, but four-row diagonal importance does not
improve its held-out error. Single/two-projection ablations isolate compounding:
uniform IQ2_S only on gate `w1` gives 0.0513, only `w3` 0.0593, only down `w2`
0.0674, and `w1+w3` 0.1108. No tested subset satisfies the current 0.05 local
ceiling. None has sufficient independent-request coverage for approval anyway.
No acceptance threshold is loosened. These observations motivate richer
calibration/global policy evaluation rather than automatically publishing an
apparently improved weight codec. The original FP4 expert is 18,800,640 bytes;
mixed-projection payload estimates use native packed bytes for untouched parts.
Evidence: `records/low-tier-ffn-ablation.jsonl`; the initial whole-expert-only
screen is retained in `records/low-tier-ffn-screen.jsonl`. All jobs exited
successfully and no full model load or benchmark was needed.

### Focused capture to make idle calibration coverage achievable

Before implementing quality-weighted allocation, inspection found an upstream
coverage gap: live 16 MiB reservoirs scattered observations over hundreds of
experts, and idle calibration had no eligible cohorts. The existing global
reservoir remains the default. New opt-in `--sample-focus` concentrates accepted
samples on one main-model expert per layer, initially the first accepted expert.
Per-stratum capacity accounts for forty layers, two splits and sample width;
per-request caps reserve room for at least two independent requests when the
budget is large enough. Existing global payload/metadata accounting still bounds
all retained vectors. This is not yet a usage-optimal cohort selector.

Provisional capture only checks admission: only committed payloads choose a
target. Parent focus filters staged copies as well. After a completed local
evaluation (including rejection), reporting completes before the cohort is
released and cooled down for 300 seconds. Incomplete cohorts can yield to another
observed expert after 300 seconds; provisional checks cannot trigger rotation.
Pressure clearing releases cohort targets and vectors. No precision is published.

Ten sample tests cover valid request-separated calibration coverage, budgets,
lazy-copy exclusion, accepted versus rolled-back assignment, timeout and cohort
rotation. Nine idle tests pass, including report-before-retirement ordering.
All eighteen CTest groups pass. The actual-expert focused idle probe also passes
with synthetic disjoint request-grouped vectors: eight GPU calibration steps,
persisted rejection, released samples, and admission of the next expert. This
validates mechanics rather than actual LLM-distribution quality or approval.
Evidence: `records/focused-idle-calibration.json`, focused unit/CTest logs.
Real-traffic focus qualification and quality-weighted tier allocation remain
unfinished; the earlier HTTP passes do not cover this opt-in mode.

### Version-matched error hints and manual-server native upgrade wiring

Idle evaluations now keep bounded advisory observations for their exact baseline
and candidate versions (at most two per expert, forty by 384 experts). The hint
uses the worst all/older/recent NMSE, requires every value finite/nonnegative,
matches the full immutable version including source/record/calibration IDs, and
expires with the calibration age limit. A replacement invalid report clears the
old observation for that expert. These observations do not approve lower tiers
and are not restored as authorization from persisted reports.

Native promotion ordering can multiply accepted request/phase-balanced usage by
that estimated error within the existing memory-sized preferred hot set. All
currently supported main FP2S experts have equal incremental FP4 cost, so its
byte denominator cancels. Unknown/invalid hints conservatively use error one;
estimator failures are counted and do not fail foreground work. The old resident
version requirement, pressure pause, retry, bounded pending jobs and owner-boundary
publication remain unchanged. This is upward-only ordering, not the full mixed
precision allocator or a globally calibrated quality/latency objective.

Manual idle setup previously attached a sidecar store without a transition
controller. With retention present it now initializes transitions and the native
promotion policy at the clean startup/reset boundary, connected to idle error
hints. Duplicate enabling and active/failed/compiled contexts are rejected. No
lower-tier format is selected automatically.

All 18 CTest groups pass, including version/age matching, invalid-cohort hints,
quality-versus-frequency priority, bounded hot-set selection and fallback. The
actual-expert idle probe verifies its hint survives cohort release. A real manual
HTTP startup/request test passes with the combined native profile, MTP and focused
capture: forty cohort targets, 69 retained samples, empty staging, quality-ranked
native-only controller and correct Paris completion. It serves only native
versions, so no real promotion or lower-tier approval is claimed. The server
stopped cleanly. Evidence: `records/quality-upgrade-{ctest,calibration,http}*`.

### Quality-ranked active-sequence promotion qualification

The released-model fixture passes through the startup-enabled quality-ranked
controller with combined native kernels and stable routing. One genuinely routed
expert is explicitly placed in the existing FP2S test format; its synthetic error
hint is consumed, automatic native staging occurs, and the accepted request stays
active. Native publication and retention-hint remapping happen before the next
transaction freezes its version view. Frozen native replay and promoted native
logits are exact, ending at precision epoch two. This qualifies the lifecycle and
callback wiring, not real error-based ranking between multiple experts (covered
by unit tests), an actual NVMe miss, or acceptable compact-model quality.

The mixed fixture retains the Paris top token but changes total variation by
about 0.206 and KL by 0.141 on that position. This is direct evidence that a top-1
match alone does not approve a compact replacement. Lower-tier publication remains
explicitly configured for this test only. Evidence:
`records/quality-ranked-active-promotion.json`. The process exited successfully.

An isolated two-prompt HC-only compiled experiment is now running under a
600-second cap. It keeps the current combined native kernels and stable source
router, patches HC mixes on the main-block instances only, separates warmup /
compilation from timed runs, uses teacher-forced continuations, and compares
distribution metrics plus exact repeatability within each mode. No serving mode
or compiler compatibility guard is changed. Earlier component evidence showed
substantial HC reduction-fusion gains, but this current model experiment has no
result yet. Logs: `records/hc-only-target.{jsonl,stderr}`.

### HC numerics diagnosis and exact ordered projection result

The full compiled-HC screen completes with exact repeats and matching argmax,
but mean cross-mode TV is 0.051 on counting and 0.346 on Paris. The latter
six-position case includes forced positions after EOS and is not a valid normal
generation quality aggregate. Decode around 2.50 versus 1.97 TPS is experimental;
no serving integration follows from that result. Evidence:
`records/hc-only-target.jsonl`.

A saved-input component separates projection from Sinkhorn and tests Inductor
eager-numerics flags. Preserving the source projection reduces single-row HC
coefficient errors substantially (one node roughly 3e-6 to 3e-8); flags alone do
not make full compiled HC exact. Both 1- and 55-row actual layer-36 inputs are
tested. Evidence: `records/hc-numeric-parts.jsonl`.

A tiny standalone ascending FP32 FMA projection matches source F.linear bitwise
in all six cases (two actual HC nodes, 1/5/55 rows), but scalar loads are slower.
Loading consecutive values ahead of the same ordered FMAs addresses load
latency. Widths 4, 16 and 64 remain exact; width 64 is about 5.16–6.64x faster
than source BLAS, approximately 0.093–0.130 ms. These are saved-input results,
not universal BLAS equivalence. Production native FFI and source data remain
untouched. Evidence: `records/hc-ordered-component.json` and
`records/hc-vector{4,16,64}-component.json`, with build logs.

The isolated ordered-projection model experiment also completes successfully.
It changes only projection, retaining original normalization and Sinkhorn.
Both prompts repeat exactly within modes, have zero warm expert loads, and match
source logits bitwise across modes. Future screens stop at reference EOS and use
actual decode counts; Paris now has three valid positions. Decode is roughly
2.22–2.23 versus 1.95–1.97 TPS, with zero measured TV/KL on both prompts. This is
short target-only qualification, not MTP, concurrency, adaptive or broad model
acceptance. The runner's legacy `compiled_hc` row label identifies the candidate;
root `variant=ordered` means a HIP projection with eager original normalization.
No new serving option is enabled yet. Evidence: `records/hc-ordered-target.jsonl`.

### Opt-in ordered HC runtime integration

The ordered projection now has a separate `ordered-hc` CMake library and a small
`OrderedHCProjection` adapter. `TargetRuntime(ordered_hc=True)` and manual
`--ordered-hc` attach it to main/MTP HC blocks with stable source routing and
uncompiled source control math. Existing defaults remain unchanged. Source F32
weights, normalization and Sinkhorn are preserved; unsupported geometry/storage
or reduced-precision matmul settings fall back to source BLAS. The adapter
records calls/fallbacks and its binary identity in metrics and calibration
fingerprints. Production native FFI was not rebuilt.

The actual adapter passes exact source output checks for every row count 1..128
on both saved HC sets (256 cases), plus oversized/unaligned/strided/dtype and TF32
fallback checks. All 18 CTest groups and 12 serving component tests pass.
The integrated two-prompt A/B/B/A screen proves zero warm expert loads and exact
source logits/within-mode repeats; candidate runs record 480/240 actual backend
calls. Decode is about 2.23–2.25 versus 1.96–1.98 TPS with combined native kernels.
This is short warm target evidence, not sustained or long-context throughput.

Two interleaved MTP factual requests also pass target-only token equivalence and
Paris/Tokyo answers. They execute 972 ordered HC calls without fallback. This
does not yet qualify every MTP shape, full HTTP/adaptive behavior or broader
quality. All processes exited successfully. Evidence:
`records/ordered-hc-{dispatch,integrated-target,mtp}` and unit/CTest/build logs.

### Combined ordered-HC HTTP qualification

The full manual profile passes the standard-client live check with combined
FP4-integer/FP8-tiled kernels, ordered HC, grouped expert/dense prefill, a 1 GiB
dense cache, MTP, retention, focused sampling and idle-calibration initialization.
The test now asserts the actual HC backend and focused/quality-ranked controller
metrics. JSON/SSE completions, chat, two concurrent requests matching sequential
references, and disconnect retirement all pass. Three runtime contexts were
observed (two requests plus the base context). HC executes 5,690 calls with zero
fallbacks. All nine CPU HTTP protocol tests pass in the serving environment.

This run has poor wall latency: concurrent requests take 113.82 and 115.11 s,
with 166 admission retries across the check. Memory PSI causes budget contraction
and admission recovery holds despite substantial sampled free RAM. No speedup
claim follows from this smoke run; the existing exact warm short-target screen
remains the HC throughput evidence. Focused sampling records 534 committed samples,
retains 57 unique inputs across 40 experts, and produces no eligible calibration
cohort or precision publication. Background controller errors remain zero.
The client finishes under six minutes; the foreground server is explicitly stopped
with SIGINT and logs complete application shutdown. Evidence:
`records/ordered-full-http-{live.json,live.stderr,final-metrics.json,server.stderr}`
and unit/build logs. The broader adaptive runtime goal remains incomplete.

### Existing three-bit complete-expert screen

The saved-input FFN oracle now accepts selected codecs and routed expert IDs.
It reuses exported ROCmFPX FP3 and ggml IQ3_S quantizers/dequantizers, with 32 CPU
workers and no new native library or serving kernel. Both experiments finish
under the ten-minute cap; decoded-native arithmetic controls have zero NMSE.

| Actual layer-36 expert | Codec | Uniform / activation-weighted full FFN NMSE | Payload bytes |
| --- | --- | --- | --- |
| 76 | ROCmFP3 | 0.07185 / 0.07161 | 15,482,880 |
| 76 | IQ3_S | 0.06481 / 0.06333 | 15,206,400 |
| 181 | ROCmFP2S | 0.23732 / 0.24598 | 11,059,200 |
| 181 | ROCmFP3 | 0.08075 / 0.08109 | 15,482,880 |
| 181 | IQ3_S | 0.07224 / 0.07172 | 15,206,400 |

No complete three-bit candidate clears the existing 0.05 local threshold, and
activation weighting is not consistently helpful. Projection ablations on expert
76 are more promising: IQ3_S gate/up with native FP4 down scores 0.03851–0.03927
at 16,404,480 bytes, versus 18,800,640 native bytes (12.75% reduction). ROCmFP3
gate/up with native down scores about 0.0451 at 16,588,800 bytes (11.76% reduction).
These are exploratory local measurements, not approved tiers: each expert has
four training and five disjoint validation rows from one request, insufficient
independent-request coverage. Packed three-bit GPU serving and end-to-end quality
are untested. No limits are relaxed and no serving format/default changes.
Evidence: `records/three-bit-ffn-{screen,expert181}.{jsonl,stderr}`.

### Revalidate calibration evidence at completion

Code review found that sample freshness was checked at calibration start only.
Bounded asynchronous work can outlast that validity window. Completion now checks
coverage, request separation and timestamps again before assigning a local-candidate
verdict. Reports include coverage failure, completion time and oldest-sample time.
Nonfinite clocks/sample timestamps are rejected. An evaluation with invalid
coverage clears prior advisory error hints and supplies no replacement hint.
No serving precision publication or quality-limit change is introduced.

A CPU regression fixture has identical output/error tensors in fresh and expired
runs: the fresh candidate qualifies locally; the expired one is rejected. Five
calibration unit tests pass. The real main/0/0 GPU pipeline with deliberately aged
snapshot timestamps performs all eight GPU steps and rejects stale evidence. The
normal focused idle pipeline also passes, with fresh coverage and the existing
absolute-error rejection, including persisted reporting and cohort retirement.
All 18 CTest groups pass. The Torch-dependent completion unit runs separately in
the CPU Torch environment; CTest keeps its dependency-light policy group. Evidence:
`records/calibration-{completion-unit,completion-ctest,expired-snapshot,completion-focused}`
with stdout/JSON and stderr files.

### Opt-in automatic refinement of compact versions

`LocalRefinements` now consumes live completed calibration reports through an
idle-owner callback after report persistence. Manual
`--publish-local-refinements` enables it; the default remains off. It may replace
an already assigned, resident compact version with a different record using the
same codec, source payload and checkpoint. It rechecks limits, cohort counts,
sample signatures, finite timestamps, local error/improvement gates and the live
baseline. It cannot select a compact version for a native assignment. No quality
limits have been loosened. A compact replacement is an experimental local-quality
decision, not a global model-quality certification or an adaptive allocation policy.

The existing transition engine now accepts an expected baseline and an evidence
deadline. A stale expected baseline skips staging before any load. Expired ready
jobs retire both leases without publication. Duplicate staging may tighten but
never loosen a deadline. Existing native upgrades keep their previous behavior.
Metrics expose bounded pending version identities, readiness/deadlines, publication,
failure/cancellation counts and precision epoch. Pressure uses the existing shared
transition pause; publication remains at the existing owner boundaries.

Validation includes six dependency-light policy tests, 11 idle tests, six CPU
calibration/completion tests, 13 serving tests and all 19 CTest groups. The released
main/0/0 GPU transition test passes existing FP2/FP4 coexistence, frozen replay,
blocked-load execution and pressure cleanup, plus the new expected-version skip,
deadline tightening and ready-job expiry checks. Separate real HTTP startup checks
pass both with the opt-in policy and with it absent by default. Both short MTP
requests produce Paris, remain at precision epoch zero, and the servers are stopped
cleanly. These HTTP runs do not demonstrate a qualified real-model refinement.

The accepted path is exercised separately with a tiny synthetic 64x32 FP4 expert,
an intentionally zeroed initial FP2 sidecar and four independent sampled request
identities. The actual server quantizer and eight GPU calibration steps produce a
local candidate with zero held-out NMSE versus baseline NMSE 1.0. The idle callback
evicts its evaluated candidate, stages a fresh sidecar load behind an IO gate, and
the old compact expert remains executable while that load is blocked. Finishing
the load alone leaves the manifest unchanged; an owner poll publishes it. The new
expert exactly matches native execution on additional inputs, and the frozen old
version remains usable. This is pipeline correctness on constructed data, not
released DeepSeek quality or throughput evidence.

The synthetic fixture explicitly includes every codebook endpoint in each half
block. An initial random-only fixture exposed the documented narrow scale search:
an absent maximum can put an exact scale outside the fitter's five candidates,
leaving small weight error even for representable inputs. No codec implementation
or source checkpoint was changed to make this control test pass. The real-model
FP2 candidates remain above the existing error threshold. Automatic initial tier
allocation, native downgrades, broader quality and good sustained TPS still remain
unfinished. Evidence: `records/local-refinement-*`, particularly
`gpu-pipeline.json`, `transition.json`, both HTTP JSON records and unit/CTest logs.

### Experimental initial compact assignments and bounded retries

The all-native startup gap now has an opt-in path:
`--assign-local-initial-tiers`, requiring retention, sampling and idle calibration.
Calibration records the assigned version before asynchronous initialization and
reports a separate `initial_choice`. The existing refinement verdict is unchanged.
Uniform and weighted records are evaluated against the same native full-expert
outputs. The usual held-out improvement/cohort screen chooses the weighted record
when suitable; otherwise an eligible uniform record can be selected. Existing
absolute error and request-separated coverage limits apply without relaxation.
An exact uniform record can therefore qualify initially even though its refinement
verdict correctly says `reject_no_improvement`.

`LocalInitialTiers` shares the immutable provenance/freshness checks and transition
engine with refinements. It additionally requires a native assigned version, an
actual payload saving and exclusion from the active native hot set. Current bytes
come from the source catalog and supported compact layout. The old version must
already be resident; missing sources do not synchronously load just to demote them.
Staging holds both versions against the shared budget and retains the evidence
deadline through publication. No activation or KV dtype changes are introduced.

Qualified nominations survive temporary residence, pressure, hot-set and cache
conditions in a bounded queue (64 default, metadata only). Owner ticks scan at most
eight fairly, with five-second backoff after cold-source or staging failure.
Expired or superseded evidence is removed, and failed asynchronous loads may retry
while the assignment/evidence remains valid. This avoids discarding a qualified
cohort merely because the server has not yet reached its residence interval.
Publication timestamps, changed only by successful version changes, provide a
60-second default residence interval in both directions. Native upgrades skip
known zero-error versions with no estimated quality benefit; stale/unknown error
hints retain the conservative upgrade behavior. Defaults without the new flag keep
the previous residence interval of zero for native upgrades.

Idle owner maintenance can now retire/publish ready transitions without waiting for
a new request, guarded by absence of request contexts, saved views and verification
transactions. Initial selection also retries after accepted route updates. The
public HTTP paths and model math are unchanged; this is not a speedup claim.

The synthetic native-start GPU pipeline passes server-owned quantization, independent
request calibration, blocked fresh sidecar loading, continued old execution, atomic
owner publication, exact new/native replay and frozen-old usability. Its native
payload is 3,264 bytes and compact payload 1,920 bytes; the 1,344-byte saving is for
the constructed 64x32 expert only. The released main/0/0 expert with synthetic
disjoint vectors is rejected by the initial policy, queues nothing, and leaves the
manifest native at epoch zero. Both are component evidence, not actual-workload
model quality, allocation optimality or TPS acceptance. Evidence:
`records/initial-tier-gpu-pipeline.json` and
`records/initial-tier-released-expert-rejection.json`.

Final regression checks pass all 20 CTest groups, 15 serving tests and eight CPU
calibration/completion tests. The ten initial-tier policy tests include retained
residence deferral, expiry, bounded nomination metadata, pressure recovery and cold
source backoff. The existing compact-refinement GPU pipeline still passes after
factoring its evidence validator for reuse. Real HTTP MTP startup checks pass with
both selectors enabled and with both absent by default; they expose residence
intervals of 60 and zero respectively, with no compact assignment or queued
nomination from the short factual request. Both servers log complete shutdown.
Evidence: `records/initial-tier-{ctest,serving-unit,calibration-unit,policy-unit}`,
`legacy-refinement.json`, `http.json` and `default-http.json` with companion logs.

This closes the initial local-assignment control-path gap, not the full adaptive
runtime objective. Released-model compact eligibility, global quality validation,
an effective allocation objective across tiers, additional low-bit formats,
long-context qualification and good sustained throughput remain unfinished. No new
prefill/decode speed claim follows from these correctness checks.

### FP8 vector projection: measured dominant cost and opt-in integration

A fresh warm decode profile uses integer FP4, tiled FP8, stable source routing and
ordered HC, with zero expert loads. FP8 dense projections consume 166.69 ms of
366.88 ms summed GPU kernel time (45.4%); integer FP4 projections consume 84.23 ms.
The trace has 28,049 kernels across a 548.29 ms GPU span. Profiling changes host
timing, so these are bottleneck measurements, not unprofiled TPS. The profiler now
accepts named profiles/output prefixes and maps both integer FP4 and tiled/vector
FP8 events to validated host shapes. Evidence: `records/current-decode-profile.json`
and `records/current-decode-trace.json.gz`.

The new projection reads four adjacent E4M3 bytes in one word per lane and assigns
eight lanes per output. Three width-eight shuffle stages on each component map to
the original width-32 offsets 16/8/4; local `(p0+p2)+(p1+p3)` preserves offsets 2/1.
The same ascending group-scale FMA and BF16 rounding follow. Original packed weights,
activations and scale layouts stay unchanged. No persistent repack or temporary
weight/activation buffer is needed. The separate strict-math library shares source
between the experiment and runtime; production native FFI is not rebuilt.

The synthetic probe compares tiles 1/2/4/8 against the current tiled FP8 kernel.
The runtime-library screen passes 48 cases, including all byte codes, NaNs, signed
zeros, varied/extreme scale codes, tails and multiple rows. Larger single-row
matrices improve roughly 1.4–2.1x; 1,024x4,096 single-row is around parity or worse.
The opt-in `fp4_integer_fp8_vector` profile therefore uses tile four only for
N>=2,048, K<=8,192, rows<=16 and aligned storage, retaining existing fallbacks.
NativeOps' full type/shape/scale/device/stream/inference checks run first. Boundary,
unaligned, invalid-operand, nondefault-stream and reset checks pass. Integer FP4
dispatch remains exact with the new combined profile.

The first isolated model adapter patched only the expert-pool operator instance,
so its candidate call count was zero. That run is preserved under
`fp8-vector-target-inactive-adapter` and is not candidate-performance evidence.
The adapter was corrected to cover dense instances and now requires nonzero actual
candidate calls. The isolated replay then improves counting decode about 2.24 to
2.58 TPS and tiny prefill about 3.89 to 5.03 TPS, with exact logits and no warm loads.

The actual runtime profile reproduces the gain with complete validation: counting
prefill 5.028/5.075 versus 3.857/3.923 TPS, decode 2.570/2.574 versus 2.241/2.235.
Paris prefill 4.584/4.563 versus 3.531/3.609, decode 2.600/2.580 versus 2.236/2.246.
Runs are A/B/B/A, stop at source EOS and have exact logits and zero warm expert loads.
Actual dense dispatch counts are 1,260 per counting candidate and 630 per Paris
candidate. This is roughly 15% strict decode improvement on these tiny contexts,
not a long-context or broad quality result. Interleaved MTP factual token equivalence
also passes. All 20 CTest groups, 15 serving tests and eight calibration/completion
tests pass. Full HTTP/adaptive qualification is recorded below; no completion or
sustained-throughput claim is made. Evidence: `records/fp8-vector-{runtime-component,
dispatch,integer-dispatch,target,integrated-target,mtp}` and build/unit logs.

### Vector profile combined HTTP qualification

The real OpenAI-client screen passes with vector FP8, ordered HC, grouped expert
and dense prefill, a 1 GiB dense cache, MTP, retention, focused capture, local
refinements and initial-tier assignment enabled. It checks JSON/SSE text/chat,
two concurrent requests against sequential references, disconnect cleanup and
actual dense vector dispatch. It observes three contexts (two requests plus base),
5,197 vector calls, 9,402 FP8 fallbacks and 5,690 ordered HC calls without fallback.
Precision remains at epoch zero: no eligible compact nomination or precision
publication occurs, so this is not real-model mixed-tier quality acceptance.

Concurrent requests take 60.28 and 61.31 s, with 113 pressure-admission retries
across the screen. This is poor interactive latency and not a controlled speedup
comparison with earlier HTTP runs; expert IO, memory PSI and admission vary.
The warm target replay remains the throughput evidence. The server is explicitly
stopped and logs complete shutdown. Evidence:
`records/fp8-vector-http-{live.json,live.stderr,final-metrics.json,server.stderr}`.

The matching warm vector-profile trace also completes with zero expert loads.
FP8 projection time falls from 166.69 ms to 112.26 ms (58.98 ms in 210 vector
projections plus 53.28 ms in 400 retained tiled projections). Integer FP4 stays
about 84.3 ms. Both traces contain 28,049 kernels: this gain comes from faster
projection execution, not fewer launches or lower numerical precision. Summed GPU
kernel time falls from 366.88 to 312.71 ms; profiled GPU span is 514.45 versus
548.29 ms. Profiler overhead/host scheduling prevents interpreting those spans as
unprofiled TPS. Remaining launch/control costs, FP4 projections and smaller FP8
shapes are still substantial. Evidence: `records/vector-decode-profile.json` and
`records/vector-decode-trace.json.gz`, compared with `current-decode` records.
The full adaptive-runtime objective remains incomplete.

## Hard64K targets and bulk execution experiment

The acceptance target is now explicitly≥500 uncached prefill TPS and≥10 decode TPS after64K input. `docs/PERFORMANCE_64K_ACCEPTANCE.md` separates those gates from short component measurements. Commitf5f5f27 records an18–37× single-expert transient bulk-GEMM opportunity over the current native path (128/512routed rows), and48–70× with resident expanded/fused gate/up compute. Resident expansion is70.8MBper expert and cannot be generalized to an unbounded collection.

The opt-in `--bulk-prefill-gemm --stable-routing` profile enables the existing ungrouped full-GEMM expert/dense paths without changing router math or official checkpoint bytes. Default execution is unchanged. This profile has not passed global quality: a57-token native/expert-only/dense-only/combined/native-confirm sequence produced TV0.0757/0.2899/0.1595 for the three alternatives, with exact native-confirm logits. All chose the same first token. Candidate7.99short-prefill TPS does not meet the64K gate and is not a controlled speedup: expert loads differ across ordered runs. Actual combined dispatch records1220dense vendor calls and4221cumulativeexpert calls over the isolated sequence. Evidence: `records/bulk-target-prefill-isolated.json`; nine HTTP unit tests and invalid-CLI admission pass. This experiment motivates replacing the prefill execution architecture, but is not completion or a production recommendation.

## Fused sparse attention and TileLang wave32 fix

`--fused-sparse-attention` adds an explicit experimental compiled kernel path to target attention while leaving default and MTP-draft execution unchanged. The official64-key online algorithm is retiled for the64KiBworkgroup shared-memory limit; a scoped HIP `AllReduce` specialization fixes TileLang's wave64 assumption on gfx1151. The installed dependency and original checkpoint are unchanged. Saved inputs,64K-KV component shapes, masked/duplicate/tail cases and guarded dispatch pass. The1024-query/512-selected-key component is5.66×faster than the eager reference (19.29vs109.23ms). This is attention-only and not the64Kmodel gate.

The short whole-target reference/fused/reference-confirm run records120actual fused calls with no fallback, but nontrivial final distribution drift and a changed third argmax. The source-confirm is exact. Global quality and controlled full-model throughput remain pending; no new default or completion claim. Details and evidence are in `PERFORMANCE_64K_ACCEPTANCE.md`.

## Batched NVMe Engram path for long initial prefills

An additive native gathered-row API and opt-in `--batched-engram` remove per-row catalog/Python overhead and allow bounded long initial-prefill index batches. Original FP8/E8M0 table storage and BF16 decoded values remain unchanged.4096matched warm actual rows take3.3–3.5ms instead of224ms in the final Python control (~64–68×), while cold65536-row gathers still take2.1s. RealGPUboundary/masked/duplicate/closed-lookup checks pass;20core and20sanitizer CTestgroups pass, as does the legacy checkpoint-loader GPU regression. Evidence and limits are in `PERFORMANCE_64K_ACCEPTANCE.md`; no new full-model TPS claim yet.

## Large-batch fallback fix and first64K admission failure

The first65,536-token candidate failed at layer2 on the65,535-row BF16 launch limit, after completing the first two layers. There is no64Kperformance result. The high-level BF16 adapter now safely tiles independent rows. Investigation also found that large/hot expert batches exceeded transient scratch and silently selected scalar projections. Chunking these GEMMs instead gives101.2× on a measured8192-row real expert component (5.189s→51.26ms), zero fallback, bounded scratch and7.47e-9local FFN NMSE. This is a materially larger defect/fix than the earlier micro-optimizations; full-model validation remains pending. Evidence and the CPU-only suffix dependency planner are documented in `PERFORMANCE_64K_ACCEPTANCE.md`.

## Stop rule, experimental suffix execution, and calibrated base compatibility

The repaired native64K trial was stopped once236.73s had elapsed by layer19;500TPS was already impossible, and no completed rate is reported. Native-only streaming and per-expert host dispatch remain inadequate. Suffix execution is integrated behind an explicit non-MTP flag, but its1024-token strict replay admission failed because even the full-reference repeat had small distribution drift. All three tested tokens match and non-window persistent caches are exact; this is still not full-model fidelity qualification. Existing calibrated FP2S bytes are readable by the compact codec, but the measured two-expert FFN errors (~0.22) fail the current local0.05gate. Further work must combine packed grouped expert kernels, residency and global quality/performance evaluation. See `PERFORMANCE_64K_ACCEPTANCE.md` for evidence and limits. Neither hard64Ktarget is met.

## Explicit host-mapped weight component

An optional HIP/DLPack file-range mapper passes small actual compact-weight execution, handle/tensor ownership, checkpoint-preserving private-map, invalid-range and nondefault-stream release tests. A3.7MBactual projection incurs zero extra Torch CUDA weight allocation and matches ordinary device weight output bit-for-bit. It is~27%slower on this warm single-row scalar component. Full158GiB residency is untested; the mapper is not yet integrated with serving/cache policy and its final release conservatively synchronizes the GPU. This is a component enabling residency experiments, not a model TPS improvement or precision-quality approval. Evidence: `records/mapped-weights-probe.json`.

### Imported compact base and mapped cache admission

The experimental external-release store now uses distinct quantizer provenance
and the real pool's immutable version/budget/lease/event machinery. Native plus
mapped-release mixed FFN execution passes on real expert weights with1.083e-9
operator NMSE. No extra Torch device copy of the imported weights is allocated.
`quality_approved=false` remains explicit: full-base/model quality, physical RAM
peaks, pressure/upgrade stress and64K500/10TPS are still unproven. See
`records/external-base-cache-probe.json` and `docs/PERFORMANCE_64K_ACCEPTANCE.md`.

### Bounded attention/FFN workspace and recoverable benchmark requests

Full warming now succeeds for12800imported compact experts. The136GiBpilot then
stalled on layer0GPUallocation and swapped heavily; it has no completed64KTPS.
It was terminated and GPUallocation returned to idle without root intervention.
The detailed failure is retained in the64Kacceptance report.

The opt-in NativeAttention query/output tiler keeps full QR/KV/index semantics
while avoiding full8GiBquery and8GiBattention-output tensors. Small real-kernel
submodels have exact outputs/cache comparisons and lower temporary allocation.
Retiring consumed FFN intermediates halves the measured32K/top6FFN peak with
exact output. Wider routed batches are now configurable up to32768rows. Fused
decode additionally passes saved real expert activations at maximum1.60e-10NMSE
versus the same-weights reference. Full-model numerical checks, imported-precision
quality and64K500/10TPS remain unproven.

Startup verification can reuse a guarded local proof only after fresh expert
hash validation over unchanged before/after file/header states. Cold verification
uses a fresh reader/cache; stale pool hashes cannot satisfy it. Helper unit and
mocked-reader assignment tests pass, but real proof creation/restart replay are
still pending. Benchmark requests also have an external600spidfd watchdog to
handle native blocking;25core CTest groups pass. None of these checks completes
the adaptive/MTP/concurrency/quality requirements.

### MTP feature windows with suffix prefill (component integration)

Suffix prefill can now retain the native MTP feature inputs from its target layers,
including the released checkpoint's layers37/38/39, without computing discarded
prefix queries. It captures the HC-mean **before** each target block, as the official
model does, and returns only the final `window_size` logical rows. Those rows are
already covered by the suffix dependency plan. No fabricated prefix features or
full64K feature tensor is returned.

`TargetRuntime.seed_draft(..., initial_tail=True)` explicitly admits a complete
initial window when draft state is empty; subsequent appends still require exact
contiguous positions. HTTP speculation selects that path only for a shortened
initial feature tensor. Existing full-feature and short-prompt calls retain their
contract. Native MTP weights remain unchanged and resident through the existing
MTP pool; this change does not quantize them or accelerate verification kernels.

Four CPU semantic cases check target-input feature positions against a small full
model, the initial-tail/contiguous-append contract, rejected gaps/partial windows,
and legacy full initial seeding. Sixteen serving tests pass, including explicit
tail seeding before draft generation. See `records/suffix-mtp-{feature,serving}-tests.log`.
These use deterministic toy blocks/fake serving, **not** released-model numerical,
MTP acceptance-rate or throughput qualification. GPU attention/cache equivalence
and real MTP/suffix execution remain required before treating the combination as
qualified. The concurrent64K pilot started before this change and executes its
recorded earlier source fingerprints, with MTP disabled.

The small real DSpark attention test now also seeds directly from each complete
initial tail at its actual nonzero logical position. Prefix lengths3/8/11/19,
including ring wraps, preserve exact window state and the next12draft outputs
against the full-seed reference. This is real GPU operator-flow evidence, still
not released full-model MTP/suffix qualification. Evidence:
`records/suffix-mtp-draft-attention.log`.

### Remaining64K HC allocation and new isolated candidates

The next128GiB-budget64K trial passed the same matched-attention startup gate
exactly, then failed in layer0 `Block.hc_post`, before producing a prefill result.
The eager expression forms a float32 `[65536,4,4,5120]` product (~20GiB), plus
reduction/add temporaries. Torch reported38.91GiB allocated when another5GiB
allocation failed. This is a distinct workspace problem from query/FFN storage;
no64K speed is claimed. Preserved evidence:
`records/external-initial-65536-hc-oom.{json,log}`.

`python/ds41_hc_fused.py` and `experiments/check_fused_hc.py` prepare an isolated
Inductor fusion of the existing HC pre/post expressions. Precision-cast emulation
is enabled (also disabling FP contraction in this installed Inductor); projection,
normalization and Sinkhorn remain separate. Full-size allocation/numerical tests
are prepared but **not yet run**, and the candidate is not selected by the runtime.

An independent fused index-score candidate reuses Gufo's cached-key-fragment,
16-query/128-key WMMA design. The original source, clean revision, hash and MIT
license are preserved in `third_party/gufo`. The standalone variant uses native
BF16 inputs, explicit BF16 dot/product rounding and a BF16 score output, without
the `[queries,heads,keys]` intermediate. Its separate library builds successfully;
`experiments/check_fused_indexer_score.py` prepares correctness/workspace/timing
comparisons including late queries at65536. **No GPU result or runtime selection
is claimed yet.** It does not change KV precision or indexer source updates.

### Compositional MTP test rejection and teardown diagnostic

The first8-layer random native-weight Transformer probe rejected the suffix/MTP
combination: feature NMSE0.00504, initial-logit NMSE0.000139 and max-cache
NMSE0.01481. Draft token IDs matched, but that does not override the failed gate.
See `records/suffix-mtp-transformer-batch-math-failure.log`. Vendor batch-dependent
projections remain a possible confound, not an established cause. The revised
probe fixes row-control/BF16 projection arithmetic, writes results before gates,
and completes a full-reference repeat before asserting. That rerun remains pending.
This failed experiment prevents claiming full-model qualification from the earlier
passing feature-position and draft-tail component tests.

After its assertion, process3027102 remained in uninterruptible kernel teardown
at `__synchronize_srcu`; the GPU was idle with ~84MB GTT usage. No competing GPU
probe was allowed through the suite lock. Unprivileged kernel stack/log access
was denied. A root diagnostic notification was sent requesting:

```sh
sudo sh -c 'cat /proc/3027102/stack; dmesg -T | tail -n 200' > /home/llm-server/ds41-adaptive-runtime/records/root-gpu-teardown.log
```

No reboot/reset has been requested or performed. The observed state is recorded
in `records/small-mtp-teardown-wait.json`; recheck the actual PID/handle before
assuming it is still live. CPU preparation continues; GPU probes wait for teardown
or a diagnosed recovery. Manual launch/no autostart remains unchanged.

### Compiled HC opt-in and request-boundary integration

`TargetRuntime(..., fused_hc=True)` and the manual server's `--fused-hc` now
select the prepared compiled pre/post operators. The option stays off by default
and is experimental: no GPU numerical/memory/performance pass has been obtained.
It is independent of the old compiled-math control profile, which cannot overwrite
its methods silently. Clean-context/checkpoint/transaction guards protect both
enabling and disabling; failed backend construction publishes neither method.
The original HC projection, normalization and Sinkhorn method stays selected.
Operator counters appear in native runtime metrics.

The prefill pilot accepts `--fused-hc --smoke-hc-compare` to compare eager and
compiled HC on two teacher-forced positions before attempting long inference.
It may be combined with the existing attention query-tiling comparison, with
matched dense GEMM geometry. The0.02TV gate is unchanged. This control path and
its GPU fusion are not yet exercised against a real model; prepared configuration
is not evidence of passing it.

Five CPU runtime-selection tests pass, including original-method restoration,
failed construction, inactive dirty contexts and conflicting compiled selection.
Sixteen existing serving regressions also pass. Evidence:
`records/fused-hc-selection-tests.log` and
`records/fused-hc-serving-regression.log`. These use a mock math backend and do
not claim compiled GPU equivalence. The GPU component tests and revised MTP
Transformer replay remain next, after process3027102 teardown/root diagnostics.

### Reboot recovery, default debugger and first fusion measurements

Root diagnostics confirm an amdgpu kernel oops in `amdgpu_vm_pt_free` after the
64K OOM/mapping failure. The subsequent stuck close was in the NPU driver's
`amdxdna_drm_close` / IOMMU notifier path. The log proves the kernel failure;
it does not identify a specific initiating defect or prove NPU computation was
involved. The user rebooted. Relevant stack/oops lines, excluding unrelated
network logs, are in `records/kernel-teardown-relevant.log`; recovery identity
and raw-log digest are in `records/kernel-recovery.json`.

At the user's request, `scripts/native-python.sh` now defaults to batch GDB with
all-thread native backtraces on a stop, preserves child exit status, passes
expected timeout/pipe signals, leaves ASLR enabled and disables debuginfo network
fetches. `DS41_DEBUGGER=none` is an explicit diagnostic/performance control.
Three CPU-only launcher checks pass, including deliberate SIGSEGV stack capture.
GDB provides user-space stacks; it cannot recover a kernel oops.

The isolated compiled HC test exits normally under GDB. At65536rows, HC post
extra Torch allocation is30GiB eager versus2.5GiB compiled; all1,342,177,280outputs
match exactly. HC pre falls10GiB to0.625GiB, with NMSE1.55e-10. Smaller128/257-row
cases also have some BF16 differences, so whole-model numerical qualification
is still required. Single-event GPU-region timings are preliminary, not model
throughput: post353.1/91.4ms and pre116.2/28.1ms (eager/compiled). Evidence:
`records/fused-hc.{json,log}`.

The fused index-score component also exits normally. In the late128-query,
32768-key,64-head case, extra Torch allocation falls1,082,130,432to8,388,608bytes,
and best-of-three GPU-region time17.67to4.74ms. Score NMSE8.86e-12 with85of4,194,304
BF16values different; no selection/global-quality approval follows from this.
The actual model has32index heads, so that geometry still needs measurement.
Evidence: `records/fused-indexer-score.{json,log}`. Neither component establishes
64K model TPS or automatic mixed-precision/MTP completion.

The revised random Transformer test still rejects fidelity. Its **full-reference
repeat also drifts** (feature NMSE0.000268), comparable to the suffix feature
NMSE0.000261. That means suffix scheduling alone is not established as the cause.
The failing full/suffix/repeat evidence is preserved in
`records/suffix-mtp-transformer-fixed-failure.json` and
`records/suffix-mtp-transformer-fixed.log`. Further isolation is required;
the suffix/MTP combination remains unqualified.

### Preserve eager HC association before reattempting64K

The first whole-model HC fusion gate failed prefill TV0.03504 (same argmax),
with following decode TV0.0004166. It stopped before measured inference:
`records/fused-hc-target-smoke.{json,log}`. The generic compiled reduction tree
had changed a small number of BF16 midpoint results; small operator NMSE did
not justify accepting the model-level change.

The compiled functions now spell out the eager four-accumulator **left-fold**
association for HC pre/post, while preserving F32 intermediate rounding and
BF16 output. All ten component cases now match every tested output exactly,
including65536rows for both operations. Peak allocations stay0.625GiB(pre) and
2.5GiB(post), versus10GiB/30GiB eager. Preliminary single-event GPU regions are
15.23vs116.32ms(pre),75.75vs353.93ms(post). These remain component regions,
not model TPS. `records/fused-hc.{json,log}` contains the new result; the earlier
nonordered fusion evidence is preserved as`records/fused-hc-tree-sum.{json,log}`.
The component gate now requires exact tested values, not only small NMSE.
The whole-model gate remains unchanged and must pass before long inference.

### Post-reboot continuation: exact HC and deterministic index selection

The ordered HC implementation passed the whole-model 128-token startup comparison:
all 129280 logits match exactly at both teacher-forced positions with matched
64-row dense projections. The resumed 65536-token trial has entered prefill and
passed the former layer-zero allocation failure. Its final rates remain pending;
see `records/external-initial-65536-ordered-hc.json`. This is a 16-output diagnostic,
not the required 128-output acceptance run, and external FP2S quality remains
unapproved.

The small random native Transformer isolation test identified unstable index
boundary ties: replacing index selection with stable descending score ordering
(lower index wins ties) makes full, suffix and repeated-full outputs, cache state,
MTP seed/draft, and three target continuations exactly equal. Evidence:
`records/suffix-mtp-stable-index.{json,log}`. This diagnostic uses scoped stable
argsort; it is neither released-model qualification nor a fast selection kernel.

An opt-in `--stable-index-ties` serving/benchmark path now packs the original BF16
score and inverse index into unique positive 48-bit priorities, then selects and
returns ascending indices. It follows Gufo's documented key ordering without
requantizing the scores. The priority mapping is compiled by Inductor; selection
uses Torch top-k. It also covers short prefill and single-position decode, with
local continuation candidate coordinates and original cache/RoPE offsets. Default
selection is unchanged. Clean-context guards prevent changing selection midstream.
Four ordering tests (including every non-NaN BF16 code and 65536-key ties), four
indexer-flow tests and five runtime-control tests pass on CPU. GPU qualification
is pending; `experiments/check_index_topk.py` and the Transformer probe's
`--stable-index-ties --selector-implementation priority` exercise that next without
loading the full checkpoint. This mode is experimental and is not yet a speed claim.

Deterministic selection also covers the first-level candidate block maxima, with
the original newest-block pinning and unreachable-block removal. Stabilizing only
final key selection would leave candidate-source ties uncontrolled. A fifth CPU
flow test checks block ties, pinned newest blocks and unreachable padding.

### Completed post-reboot64K diagnostic

`records/external-initial-65536-ordered-hc.json` completed normally under GDB:
65536 uncached input tokens in304.475s (**215.243TPS**), followed by15 actual
strict decode forwards averaging **0.8456TPS**. These miss500/10. There were2807
expert loads during prefill. Setup/source verification/warming is excluded from
these rates. The16-token output count is a diagnostic, not full acceptance, and
quality remains unapproved for this compact base.

One extra decode, excluded from throughput, takes1.344s under profiling, loads17
experts, and launches18658 kernels totaling268.468ms of summed GPU duration.
That sum does not partition wall time or isolate CPU versus IO. Top kernel groups
include native FP8 tiled matvec61.50ms/400 launches, FP8 vector58.09ms/210,
F32 control projection23.34ms/80, concatenation20.11ms/78, and routed expert
GEMV gate/up10.67ms/40 plus down7.34ms/40. This directs attention to dense
projections, large eager control launch counts, and cache/host stalls rather than
assuming experts alone dominate. The trace is saved locally as
`records/external-initial-65536-ordered-hc-decode-trace.json.gz`.

The fixed warm preference protects12040 arbitrarily selected low-ID experts and
leaves a much smaller nonpreferred replacement pool. This is an experimental
prefill scan policy, not the intended adaptive serving policy. A follow-up should
measure switching back to ordinary LRU after prefill, with load counts and exact
same-weight token/logit checks. It must not attribute an IO-policy change to a
kernel speedup. The observed17 loads in one profiled token alone do not establish
steady-state cold-load frequency over a long conversation.

### GPU qualification of deterministic selection and actual indexer geometry

The first compiled priority expression hit an Inductor signed-int32 range error
on literal4294967295. Replacing inverse-index OR with shifted-score minus index
preserves the same ordering without that literal. Failure logs are retained;
there is no eager fallback. The corrected GPU selector exactly matches stable
argsort in all three tested shapes, including128queries×65536keys/top512;
that case takes3.606ms per warm GPU region and64MiB priority storage.
`records/index-topk-gpu.{json,log}` contains the pass.

The production priority selector also passes the small native Transformer replay
probe: full/suffix/repeated-full logits, features, caches, MTP seed/draft and
three target continuations are exact (`records/suffix-mtp-priority-index.{json,log}`).
This validates the generalized short/decode indexer paths in that controlled
model; full released-model and quality qualification remain outstanding.

The fused index-score component now includes actual32-head,65536-key geometry.
At128queries it measures17.486→5.818ms, extra allocation1090519040→16777216bytes.
391of8388608 BF16 scores differ, NMSE3.61e-11; the selected IDs are identical
on this random FP4-QAT sample. All eight component cases pass. This is still an
unwired experimental operator, not a whole-model speed/quality result. Evidence:
`records/fused-indexer-score.json` and`records/fused-indexer-score-32heads.log`.

### HC control launch reduction: graph control and reused Gufo fusion

A no-arithmetic-change single-token graph of the original Torch split/Sinkhorn
passes exact outputs and lifetime tests, but only changes0.405→0.283ms per HC4
call in this component. It is preserved as a diagnostic (`ds41_hc_graph.py`,
`check_hc_graph.py`, `records/hc-graph.*`) and is **not** selected by the runtime.

The unmodified Gufo `hc4_split_one` is much faster (~0.021ms vs0.40ms), and
pre/post coefficients match in every tested case. Its comb coefficients differ
by a few F32 ULPs. Rather than accepting that from small NMSE, a focused GPU probe
identified the reference associations: four-way softmax sums use alternate
pairs, contiguous sums adjacent pairs, and strided column sums an ascending
fold; epsilon is added after the sum. The Gufo adaptation now preserves those
orders. All coefficients match exactly for two captured layer36 nodes and
random1/128/2048/65536-row cases. The65536-row region is2.660→0.261ms.
The original function and source/hash/MIT provenance remain preserved separately.
Evidence: `records/hc-reduction-diagnosis.log`, `hc-split.json` (original Gufo),
and `hc-split-torch-order.{json,log}` (adapted exact tested cases).

The experimental `--native-hc-split` runtime flag changes only split/Sinkhorn,
retaining ordered/native HC projection and F32 storage. It binds one guarded
operator to main and MTP blocks, requires ordered/deterministic HC control,
rejects active/saved/failed contexts or compiled-host overlap, and restores the
reference callback when disabled. Four CPU selection tests pass. The paired
128-token whole-target startup gate in `external-hc-split-256.json` passes with
exact logits at both prefill and teacher-forced decode positions. Its following
256-token diagnostic/profile is still pending; no new64K rate is claimed.

The fused index-score component is also now wired behind `--fused-index-scores`
with clean-state guards and bounded128-wide geometry. Three selection tests and
six indexer-flow tests pass on CPU, including local decode/global suffix offset
handling. `--smoke-index-score-compare` independently gates it in the pilot.
The small native Transformer GPU replay with this backend is queued; no released
model fidelity/speed claim follows from the earlier component result alone.

### HC whole-model gate, fused-score replay, and small verification batches

The HC split pilot completed: its paired128-token reference/candidate logits
match exactly at both tested positions. Its256-token full prefill is53.640s
(4.773TPS, including new expert admissions), and15 decode steps average2.150TPS.
The extra profiled decode launches8105kernels and loads3experts. This differs in
context/cache/precision-selection setup from the215/0.846TPS64K baseline, so
**it is not a measured64K speedup**. The profile's F32 projection group alone is
170.7ms versus23.3ms in the earlier64K profile; clock/memory/profile variability
needs investigation rather than claiming a clean timing ratio. Evidence:
`records/external-hc-split-256.{json,log}` and local compressed decode trace.

The fused index-score backend passes the controlled random native Transformer
full/suffix/full-repeat replay with stable priorities: all tested logits,
features, caches, MTP seed/draft and three continuations are exact. This uses
128-wide index heads to exercise the real fused operator. Evidence:
`records/suffix-mtp-fused-index.{json,log}`. Released-model selection validation
is still needed at a prefix larger than top512 keys.

A new64K trial therefore uses a1024-token paired startup gate, both fused HC
split and index scores, stable ties, and the same128GiB compact expert budget.
After prefill it explicitly clears the fixed low-ID eviction preference and
releases unused Torch allocator blocks; transition latency/memory is reported
separately, with per-decode expert-load and process-I/O counters. Those are
explicit policy/workspace experiments, not hidden kernel gains. Suffix progress
now reports the19decoder layers instead of appearing frozen after source layer20.
The trial is live at `records/external-initial-65536-fused-control-index.*`;
the600-second inference cap still applies (setup/warming excluded).

Small verification batches were skipping the existing grouped expert backend
solely because of its host-side32-row threshold. Reusing the unchanged grouped
kernels at actual5120/2304 dimensions gives the following resident synthetic FFN
wall times (including route preparation, quantization and ordered combination):

| Weights | Rows | Existing reference ms | Grouped ms | Speedup |
| --- | ---: | ---: | ---: | ---: |
| Native FP4 |2|5.773|3.707|1.56x|
| Native FP4 |5|12.932|3.781|3.42x|
| FP2S |2|9.293|1.720|5.40x|
| FP2S |5|19.270|1.956|9.85x|
| Mixed |2|7.576|2.886|2.63x|
| Mixed |5|15.933|2.994|5.32x|

FP2S five-row and both mixed cases match the tested oracle exactly; other
NMSE≤2.82e-9. This is a component result, not MTP acceptance/rate. Evidence:
`records/routed-ffn-small.{json,log}`. Experimental `small_batches=True` /
`--routed-small-batches` now enables that existing backend below32rows; default
behavior is unchanged and T1 continues to use the selected-expert GEMV. The
real-source five-row cache/event/failure/budget test is queued. Manual HTTP
startup now exposes the grouped main expert options and keeps mutation behind
clean-context/compiled-control guards. Full released-model MTP integration and
strict-versus-speculative rate reporting remain required.

A read-only hardware watcher now samples the live benchmark's GPU clocks, power,
temperature, process IO/state and phase every2seconds. It does not change clocks,
power settings or serving state; PID start-time identity prevents following a
reused PID. Its output is `external-initial-65536-fused-control-index-hardware.jsonl`.
This is intended to investigate the HC projection profile variation with actual
inference-phase samples, not infer a root requirement from idle clocks.

The existing released-model two-request MTP adapter test now accepts the selected
native/fused/grouped profile, records draft acceptance and actual small grouped
batch counts, and rejects an unexercised path. It is queued behind the64K trial
and real-source cache test under the same GPU lock. It uses **official native
expert weights**, not the unapproved external compact base. It compares strict
versus speculative token sequences and interleaved contexts; its short prefixes
are not64K throughput evidence. Result destination:
`records/serving-mtp-grouped-small.{json,log}`. No result exists yet.

### User-directed fast iteration: stop full runs in the inner loop

The user reiterated that random KV and synthetic inputs should be used instead
of waiting for full-model setup/prefill for operator experiments. The current64K
trial was stopped during layer8, after its1024-token paired fusion gate had
matched both logit positions exactly. It has **no completed64K TPS**. Its report
is explicitly marked interrupted; cutoff evidence is preserved. The queued
full-model MTP adapter test was canceled before execution. It remains unqualified.

A reusable `scripts/bench-kernels-64k.sh` now generates random resident KV/index
state and times decode/128-query/1024-query work at64K context without loading a
checkpoint or computing the initial prefix. The successful run finished in
seconds. Attention wall times were0.142/3.427/26.161ms; index scoring plus top-k
0.711/8.649/73.272ms. Attention reference-sample NMSE≤2.98e-9; sampled selected
index IDs match. Compilation/preparation are recorded separately. These are
component timings, not full-model TPS or quality. Workflow and command examples:
`docs/FAST_ITERATION.md`; evidence:`records/synthetic-context-64k.{json,log}`.

The real-source **five-row** cache test passed, including shared completion-event
lifetime, post-submission failure pin release, and exact insufficient-budget
fallback. Its input scope label inherited1024from the original script; the new
result explicitly records5rows and the source label is fixed. Actual grouped
FFN wall time1.761ms versus5.261ms reference (~2.99x), NMSE1.94e-8. This is a
small two-expert correctness/performance test, not a full MTP model run.

The parallel-HC projection component also completed without a model load. Both
parallel candidates pass their component NMSE bound, but differ from ordered
F32 values and have no model-quality approval. Keep the saved result for a
future targeted numerical screen; do not deploy it based only on speed.


### Fast synthetic probes identify a grouped decode improvement

No full model was loaded for these performance experiments. The bounded MoE
probe used32random FP2S experts (353894400bytes) and5462tokens/top6, matching
approximately1024routes per expert. It measured145.18ms/15.98BF16TFLOP/s with
128-route tiles versus153.39ms with64-route tiles; tested outputs are exact.
Keep128as the default. Evidence:`records/synthetic-moe.{json,log}`. The smaller
weight pool does not prove full working-set/IO performance.

A12-case synthetic dense probe found that losslessly expanded BF16 compute
copies can improve selected native FP8 projections, particularly at5rows. That
probe excludes QAT, so the follow-up tests the **complete** grouped attention
output adapter with native per32 FP8 QAT, a bounded derived-weight cache and
one batched operation for all8groups. It reuses vendor matmul and Inductor;
no new GPU kernel was written. Matmul accumulation order changes, so this is an
experimental opt-in pending released-model quality validation.

The adapter measures native/vendor/Inductor in interleaved order once per
geometry, excludes first-call compilation from selection, checks the current
operator sample, and keeps native unless a candidate is≥15%faster. It reuses the
decision across layers of that geometry. The tested selections are compiled
reduction for1row and vendor batch matmul for5/16rows. Complete warm wall times:

|Rows|Original grouped FP8 ms|Autotuned ms|Ratio|
|---:|---:|---:|---:|
|1|0.831|0.430|1.93x|
|5|3.317|1.102|3.01x|
|16|10.564|1.187|8.90x|

These are operator times, **not model TPS**. Random-output NMSE≤3.17e-9. With one
real layer36FP8 matrix (~32MB) and four captured-attention-shaped input cases,
NMSE≤2.59e-10. The captured outputs are reshaped without inverse-RoPE reconstruction,
so this is a real-weight/operator check, not original projection-input replay or
full-model fidelity. Evidence:`records/grouped-decode{,-real}.{json,log}` and
`records/synthetic-dense.{json,log}`.

Exact fallback checks cover disabled execution,17-row prefill, FP8 roundtrip
values outside BF16 staging range, and a nonfinite-reference tuning case with
strict JSON statistics. The first overflow test used2^127, which is still
representable after staging; that unsuccessful test is preserved. The corrected
range test uses the largest finite BF16. Nonfinite tuning errors are recorded as
null and never qualify an alternate backend.

Runtime/manual serving now accepts `grouped_decode_budget` /
`--grouped-decode-cache-mib` with `autotune`, `bmm` or `compiled` mode. Defaults
remain zero budget. Clean-context guards cover all requests/checkpoints and
compiled-host overlap; failed backend replacement leaves the previous binding
intact. Three CPU selection tests,16serving regressions and4calibration regressions
pass. A small real-expert pressure test verifies derived-cache reclamation,
IO-only admission, and missing-telemetry rejection without loading a model.
The cache participates in memory telemetry, calibration identity and shutdown.
Full model quality, MTP parity and64K rates for this option remain unverified;
no full-model job has been started. The final500/10TPS acceptance remains open.

2026-10-19 qualification correction: a second synthetic64K data case exposed
source RMSNorm batch-size rounding drift after the earlier passing cases.
A 214KiB actual input capture reproduces it without the model. Per-token source
RMSNorm inside verification fixes that case; the full released-weight synthetic
64K replay now matches exact logits/features/cache bytes/MTP replay. Chunk control
identity is version3. This expands narrow integration evidence, not broad quality
or actual64K throughput. See `docs/FAST_ITERATION.md` for evidence and limitations.

Uniform small GEMV is now an explicit kernel/API candidate for1..16position
verification. It reuses the existing fused selected-expert kernel with strided
route-major inputs and shared immutable leases/events. Released native-weight
synthetic64K replay passes; the fixed-dense variant evaluates five positions plus
draft seeding in0.768s warm versus1.625s sequentially. Mixed-format component
coverage passes, but pressure/fallback, learned acceptance, model quality and
actual500/10TPS remain open. It is not a new serving default. Full evidence and
scope are in `docs/FAST_ITERATION.md`.

### Bounded Engram row-span IO

The native sorted-row reader now merges profitable requests into spans bounded
at1MiB, retaining the original path for unsorted/sparse cases. Source validation,
ownership and numerical encodings are unchanged. A full real64K scale-row ABBA
comparison takes1.9495/0.9516/0.9518/1.8803s old/new/new/old, with every batch hash
equal and physical reads~3.05GB. Requests fall from~651,250 to~2,950. Prepared-row
admission now charges the additional32MiB bounded reader scratch per large job.
Thirteen host-ABI tests, eleven lifecycle tests and actual GPU masked/duplicate/
batch-tail lookup checks pass. The8K sparse prompt declines this plan as intended.
This qualifies an IO component improvement, not new model TPS. Full adaptive,
quality and500/10TPS acceptance remain open; see `FAST_ITERATION.md` and the
`engram-scale-reader-full64k` / `prepared-engram-gpu-coalesced` records.

### Opt-in expert loading/compute overlap

Native routed prefill can now submit first-chunk gate/up work while later expert
groups load, retaining existing budget admission and completion-event retirement.
Default0 keeps acquire-all behavior; manual `--routed-stream-groups 8` opts in
with routed WMMA. A384-expert/32768-position real-source layer ABBA against the
pre-change pool takes3.629/2.786/2.789/3.455s, with exact FFN outputs and~7.06GB
physical reads per case. This is about19% lower component latency, not model TPS.
Chunk-tail, hot replay, one/five-position GEMV, injected post-submission load
failure, reclaim and initial budget rejection checks pass. The first integrated
report's phase fields include warm replay (documented in its artifact note);
its cold elapsed/IO measurements remain separate. Full64K, HTTP/adaptive,
pressure/concurrency and quality acceptance remain open. See `FAST_ITERATION.md`.

### Fixed router integration: correctness passed, decode gain negligible

Opt-in fixed router preparation now seals actual parameter geometries and records
compiled kernel identities in calibration provenance. Atomic binding and CPU
regressions pass. Released-weight synthetic512/64K KV sequential/chunk and draft
replay pass exactly; the matched64K warm five-position-plus-seeding median is
0.764742s versus0.768286s before. This is no material decode gain and is not
accepted-token TPS. The earlier14x router microbenchmark used a different native
reduction baseline; actual integration already used vendor/source F32 GEMMs.
No new default, quality approval or actual64K performance acceptance is claimed.
See `FAST_ITERATION.md` and `records/released-router-fixed-64k.json`.

### Larger routed chunks screened, serving limit unchanged

Random resident native-FP4 complete-FFN testing at64K positions passes exact
32K/64K chunk equivalence:1.830s versus1.722s, with peak extra Torch allocation
3.39GB versus6.11GB. A research-only real-source64K layer ABBA test takes
4.495/3.313/3.408/4.001s for acquire-all/streamed/streamed/acquire-all. Hot replay
and lease retirement pass. This supports overlap but does not prove a large
additional geometry win or model TPS. Serving remains capped at32K chunks.

### Cache policy attribution without inference

A CPU replay through the actual eviction routine shows no evictions at96GiB
for each captured short-context topic: the observed expert union fits entirely.
Remaining modeled native decode requests average198MB/position (code) and257MB
(story), all first uses absent from prefill. More LRU tuning cannot remove these
cold misses in these traces. Prioritize quality-qualified fallback/preload and
MTP alongside resident compute. This is logical accepted-route replay, not real
NVMe traffic,64K locality or TPS; see `FAST_ITERATION.md` for limitations.

### Real compact-expert quality remains unapproved

Two actual experts tested with runtime QAT/router-weighted importance and disjoint
4/5 training/validation rows retain~0.22–0.25 FFN NMSE. Importance fitting is not
a sufficient fix; no fallback is enabled or quality gate relaxed. An initial
cross-capture split was invalidated because a saved replay duplicated training
inputs; its artifact is explicitly marked invalid. See `FAST_ITERATION.md`.

### Small-route WMMA experiment rejected by component evidence

An isolated16-route tile preserves random native-FP4 FFN outputs at1/5/16positions
but loses to64-route WMMA. At5positions, gate projection event-window time rises
2.139ms ->2.578ms and full FFN5.22ms ->5.73ms. Two short resident tests suffice;
no model run or serving binary replacement is made. Candidate source and build
recipe remain isolated for review. See `FAST_ITERATION.md`.

### Fused indexer scratch corrected; QAT compilation remains experimental

Fused score tiles no longer pay for eliminated head intermediates. Synthetic64K
query replay preserves exact indices and reduces228 ->64batches,~0.35s ->0.28s;
44MB measured tile allocation stays below142MB charged/256MiB allowed. Compiling
the existing FP4-QAT function passes finite BF16 bit-pattern/random checks and
reduces8K query QAT37.7ms ->2.2ms; opt-in benchmark injection is limited to indexers.
Combined query replay is~0.26s with exact indices. Actual three-layer64K probing
reduces index batches1821 ->512 but does not demonstrate an attention speedup
(7.84s vs7.60s). No model TPS gain or quality acceptance is claimed. See
`FAST_ITERATION.md` for memory scopes, preserved failures and next diagnostics.

### Attention score reuse has a component candidate

A native64K partial probe separates1.60s nested indexer span from7.13s layer2
attention and records six new Dynamo graphs, so it is not a steady-state result.
An isolated serial-loop kernel reuses QK/softmax across both output halves and
matches tested BF16 outputs/row replay exactly:8192/top640 improves204.1ms to180.0ms.
Unrolled versions spill registers and lose; a quarter-output variant is slightly
faster but numerically different. Keep both experimental; real-model replay,
KV/MTP qualification and actual64K performance acceptance are still required.

### Real64K layer attention replay passes exactly

The score-reuse candidate now matches all32tiles/65,536queries of the actual
first compressed-attention layer bit-for-bit, plus sampled single-row replay.
Last-tile ABBA is34.758/31.864/31.767/35.013ms (existing/candidate/candidate/existing),
an8–9% kernel gain. The probe returns baseline outputs and stops after layer2;
its extra work is not model TPS. Opt-in serving integration, full-target quality/
MTP and actual64K500/10TPS acceptance remain open. See `FAST_ITERATION.md`.

### Score reuse is now an explicit runtime/foreground server option

`set_attention_score_reuse(True)` / `--attention-score-reuse` binds the prepared
kernel at clean context boundaries, records provenance and reports actual calls.
Only qualified prefill geometry selects it; small decode keeps the existing path.
Default stays disabled. Four CPU tests and a small3-layer/real-attention-geometry
Transformer pass exact prefix, draft, cache, decode and MTP rejection/correction
replay with expected0/3calls. This loads no released weights; real full-target
quality/concurrency/64K500/10TPS acceptance remains open. See `FAST_ITERATION.md`.

### Compressor projection is the next larger target

Raw attention vendor GEMMs beat verified forced Triton by2–4x; keep them. Nested
64K attribution shows~1.50s projection/norm time within6.98s indexed attention,
with96score-reuse calls confirming the new runtime path. The BF16-stored compressor
uses a different, independent-row F32-output path. On two actual matrices/8192
BF16-origin rows, the existing tiled operator reduces168–173ms to10.5–10.9ms
(~16x), retaining F32 output and candidate row replay; old/new NMSE~6e-11 remains
unapproved. No compressor runtime change yet: preserve BF16 origin/F32 pooling,
cache tails and uniform MTP math in the forthcoming adapter. Full goal remains open.


### Compressor projection checkpoint and project review

An opt-in `--compressor-projection bf16_triton` adapter now retains source BF16
weights and F32 pooling/output where required, preserves source state owners,
and selects only at clean context boundaries. Calibration records its identity;
compiled-math selection is mutually exclusive. Default remains off.

Actual-weight state/continuation tests pass; small ratio2 Transformer MTP
accept/reject/rollback and two-context isolation pass. Three selection tests,
four calibration regressions and sixteen serving regressions pass. Preserved
fixture/harness failures are not passing evidence. Quantized-output comparison
is not bit exact (NMSE up to about7.5e-6 in the tested large case), and no
global quality approval follows.

`records/native-64k-fixed-compressor.json` completes only the first3layers:
24.654s versus27.194s previously; layer2attention4.496s versus6.976s. First-use
compilation remains in these measurements; no full-model TPS or peak-memory
improvement is claimed. See `PROJECT_REVIEW.md` for the decision checkpoint:
freeze further narrow optimization and establish one current end-to-end baseline.


### Current suffix admission clears the old repeat limitation

After the complete benchmark/profile checkpoint, existing suffix execution was
retested before further kernel work. `records/suffix-current-stable-small.json`
passes exact full/suffix/full-repeat features, logits, buffers, MTP seed/draft and
three continuation positions using random native-format weights, stable priority
selection and fused index scores. This is a small component test, not released
model quality or throughput.

The current released native1024-token full/suffix/full-confirm comparison also
passes its provisional numerical screen: suffix TV0.00001618/0.00010701/0.00031468
at prefill plus two teacher-forced decode positions; full confirmation is exactly
TV0 at all three. Non-window request buffers remain exact. This clears the old
repeat failure for this tested configuration; it does not isolate one causal fix
or prove long-context/task quality. Current HC, packed routed execution, score
reuse and compressor modes are enabled; compiled indexer QAT is deliberately
excluded to isolate scheduling. Per-mode timings have unequal cache loads and
are not controlled speedups. The former failed evidence remains intact.

A matched current64K suffix diagnostic is now justified, bounded to600s and
explicitly distinct from full quality/MTP/multi-stream acceptance.
