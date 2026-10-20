# Existing EXL3 ROCm kernels: native integration feasibility

Source-only follow-up to the [actual expert result](EXL3_ACTUAL_EXPERT_EQUAL_STORAGE_RESULT.md). No port/fork, new kernel, runtime enablement or additional GPU benchmark was performed. Upstream reviewed revision is a3bfbfd0d3c0cea67815146a19fcd2bb3f84709a in `~/llm-lab/src/exllamav3-quantizer-review`.

There is substantial existing ROCm implementation to reuse. It is more than a CUDA quantizer that happens to import on AMD:

- `exllamav3/exllamav3_ext/quant/exl3_gemm.cu` selects RDNA dispatch under USE_ROCM. Small1..8-row calls first try the existing multi-row fdot2 GEMV, with cooperative GEMM/WMMA paths for larger rows.
- `rocm/quant/exl3_gemv_rdna.cu`, `exl3_gemv_multirow_rdna.cu`, `exl3_mgemv_rdna.cu` implement single/multi-expert decode, input/output Hadamard rotation, split-K and routed reduction.
- `rocm/quant/exl3_gemm_inner_rdna.cuh` reuses the trellis decoder with native RDNA WMMA for matrix work.
- Existing routed/fused MoE entry points are in the multirow/MGEMV sources, including gate/up activation and weighted down. Their exact activation/weight ordering must be qualified against DS4; they cannot be assumed equivalent to the official FP8/BF16 boundary.

## Boundaries that need qualification

The public host API currently uses ATen tensors and the extension's device/context/Graph machinery (`quant/exl3_gemm.cuh`, `libtorch/linear.cpp`). It is not an already exposed stable C API. Lower-level `exl3_*_try_launch` functions accept raw pointers and streams, which is a plausible extraction boundary, but their implementations still depend on graph patch slots, global device parameter blocks/locks and prewarm allocation. Loading the Python extension into a native server would add Torch/Python ABI and allocator dependencies without solving ownership/admission.

Those parameter blocks are per device and reused between calls. Source comments explicitly state that concurrent streams can race, including the existing DevCtx shared locks. Our serialized owner can avoid concurrent launches initially, but a future1/2/4-stream API needs per-owner/per-stream state or explicit scheduler serialization. Prewarm must occur outside capture and be admitted; no hidden cuda/hipMalloc on the hot path. Shape-dependent selection/environment switches and all scratch/parameter allocations need attribution to the mandatory bank.

The existing kernels read **FP16 inputs** and FP16 scale/transform arrays; they do not accept raw BF16 activation bits. F32 outputs are supported. They therefore cannot be dropped in while claiming official BF16/FP8 activation semantics. Direct upstream inference also rounds/rotates activations differently from the CPU weight-only proxy. Initial actual-shape tests should explicitly compare: canonical source oracle, evaluated stored reconstruction, and upstream direct kernel with its own documented FP16 transform boundaries. Cast range/nonfinite checks are required; an input-format exception is not approved merely because quantization improved on four rows. A BF16 implementation path or measured/quality-qualified exception is necessary before default use.

## Descriptor and publication fit

Actual K2 artifacts contain three tensors per projection: `trellis` I16 `[K/16,N/16,32]`, `suh` F16 `[K]`, `svh` F16 `[N]`. The tested artifacts use the standard codebook, without an additional mcg/mul1 tensor. Each projection is2,963,968 raw tensor bytes plus its216-byte safetensors header.

The current native preferred16/10 registration and6-plane descriptor must **not** reinterpret an EXL3 pointer as IQ2 or nativeFP4. A future codec can pack each projection's existing trellis/scales into one validated aligned blob, retaining explicit offsets/shape/bitrate/codebook metadata. Three projection blob pointers then reference all nine arrays without expanding them to FP16 weights or requiring nine independently published payloads. Repacking is layout-only and must preserve the serialized values exactly. All three blobs remain one immutable expert version and one lease/event publication transaction, charged to the existing candidate/hot budget.

Both q1 and prefill need codec-aware dispatch before making such a version preferred. Existing IQ2/Q2 MMQ/MMB and paired-gate/up code cannot consume EXL3. Publishing a new preferred codec only into q1 while fresh-prefill sentinels silently continue using canonical IQ2 would hide behavior from the acceptance checks. Keep canonical fallback alive, generation/old-version rollback and ready-only publication unchanged; extend the backend codec contract rather than bypassing registry policy.

## Smallest useful next step

1. Use the already saved actual3/13 artifacts with the existing upstream API at representative n=1 and modest prefill rows, first direct per-projection and then full routedFFN. Measure arithmetic error, activation cast/transform range, scratch and latency against the qualified current paths. This is an external component gate, not engine integration or a full-model conversion.
2. If direct kernels are correct and competitive, define a narrow native stream/pointer/shape/scratch API around the existing RDNA launchers. Keep upstream device code and licensing attribution; give graph/locks/parameter buffers explicit owner lifetime and admission. No new GEMM is needed to answer this gate.
3. Add the codec to an immutable expert descriptor, then qualify both decode/prefill, mixed routes, duplicate experts, graph replay and owner publication/rollback. Only after those tests should local older/current quality and the full-sequence sentinel authorize a native learned version.

The local59.4% NMSE reduction makes this worth a bounded direct-kernel evaluation. It does not establish throughput, BF16 compatibility, concurrent-stream safety or full-network quality.
