# Implementation status

The complete accepted design is [ADAPTIVE_RUNTIME_PLAN.md](ADAPTIVE_RUNTIME_PLAN.md). Completion requires the integrated runtime and real model validation, not just component tests or a fake HTTP backend.

| Requirement | State | Evidence or next gate |
| --- | --- | --- |
| Native tensor catalog and exact expert reads | Component implemented | 96,085 tensors/48 shards; native main/MTP expert reads independently hash-checked; malformed catalog/source and concurrent-reader tests pass |
| Native BF16 FP8 FP4 kernels | Native format and FP4 GEMV components implemented | CPU/PyTorch formats and native FP8 activation quantization agree; real expert gate/up/down GPU projections exact on tested inputs. Batched/optimized operators and FP8 dense path remain pending |
| Routing collection and locality simulation | Pending | Real routing traces, cache capacity curves and combined NVMe traffic |
| Async expert cache and actual memory reclamation | CPU component implemented | Immutable leases/epochs, deduplicated loads, cancellation, LRU and budget shrink pass; real native payloads return process RSS. GPU slabs/events and pressure controller remain pending |
| Official-precision target execution and disk-backed Engram | Pending | Teacher-fidelity evaluation and complete model generation |
| Native MTP and state rollback | Pending | Accepted decode throughput and target/distribution validation |
| Mixed formats and live promotion | Publication core implemented | Delayed-load synthetic representations verify fallback availability and old snapshot lifetime; real low-tier codecs/kernels and model dispatch remain pending |
| Server-owned quantization and idle adaptation | Pending | Bootstrap without scripts, held-out improvements, restart and rollback |
| HTTP streaming concurrency and cancellation | Pending | Standard clients and 1/2/4 real streams |
| Linux pressure response and resource admission | Pending | Returned physical memory, bounded KV/workspace and foreground latency |
| Useful prefill and decode performance | Pending | Cold/warm full requests, quality tradeoffs and comparison with baseline |
| Manual launcher documentation and completion notification | Pending | Integrated acceptance audit; no autostart |

## Performance reference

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

[Native operator contract](NATIVE_OPERATOR_CONTRACT.md) records the official activation quantization and scale behavior. In particular, native FP4 experts internally consume block-quantized FP8 activations even though the surrounding hidden-state interface is BF16. Their gated intermediate is routed/scaled before BF16 conversion and the down-projection activation quantizer. The next operator implementation must preserve these details; a BF16 dense GEMM alone is not an exact substitute. No GPU-native operator or full-model fidelity claim is made by the current storage/cache tests.

## Native format and GPU operator components

`native_formats` provides BF16 round-to-nearest-even conversion, E4M3 encode/decode, E8M0 scale decoding, E2M1 FP4 decoding, official per32 FP8 activation quantization and a scalar FP4 linear oracle. C++ tests cover all finite BF16 round trips, every FP8 encoding and halfway ties, native FP4 values, scales, activation blocks and projection checks. Release and ASan/UBSan builds pass all four test groups.

The independent CPU PyTorch 2.8 reference comparison matches all672activationcodes,21scales,252FP8midpointcases and133BF16projectionoutputs exactly. It runs in the isolated `.venv-reference`; the old lab ROCm PyTorch environment fails to import due to missing `libmpi_cxx.so.40` and was left untouched. NumPy is not required by these checks. The CPU reference environment is a test dependency, not a serving requirement.

The HIP probe reads actual main layer0expert0 native FP4 matrices/scales and executes official-style FP8 activation quantization plus a per32-scaled F32-reduction GEMV with BF16 output. Gate/up each check2304outputs and down checks5120; all9728outputs match the scalar reference bit-for-bit on the fixed random BF16 input vectors. Quantization codes/scales also match exactly. No weights are requantized or expanded into a resident BF16 expert collection.

31-sample GPU-event medians: gate0.171078ms, down0.157638ms, up0.163758ms; activation quantization0.00552ms per tested vector. These are first reference kernels and warm resident single-projection measurements, excluding disk/allocation/upload. They are not optimized GEMM, full-expert/model timings or inference TPS, and do not establish NVIDIA TileLang bit parity. Source/content and binary fingerprints are in `records/native-operator-provenance.json`. Batched execution, complete gated expert arithmetic, native FP8 dense projections and native full-model teacher checks still need implementation.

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

`python/ds41_official_kernels.py` bridges the official checkpoint's kernel call signatures. The original `inference/model.py` Expert class and linear dtype dispatch execute unchanged against real main-layer-0/expert-0 packed weights, matching all 15,360 BF16 outputs over routing weights 0, 0.125 and 1.5. This supports an execution-host direction that reuses the official model structure while keeping adaptive storage separate. The full Transformer is not integrated: FP4 KV round-trip, hyperconnection and sparse attention bridge operations explicitly raise `NotImplementedError` pending implementation; MTP, GPU expert budgeting, mixed tiers and HTTP still remain. Evidence: `records/native-ffi-torch.json`, `records/native-official-expert.json`, and dependency/provenance records.
