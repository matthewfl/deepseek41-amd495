# Opt-in true-F32 HC Lt dispatch qualification

The helper and evidence are retained in the development source, but the path is default-off and is absent from the frozen measured serving binary. Set `LUCE_DS41_HC_F32_LT_CONTROL=1` only for this qualified runtime/control. No precision relaxation, graph storage rewrite, HC memo, expert epoch or transaction change is involved.

## Coherent scope

The qualified source base is b570b271; its runtime source differences from frozen bfbfe642 are documentation only. All five files in the immutable `four128k-prefetch-copies-marker-profile-v1/runtime` snapshot match `snapshot-receipt.json`. The candidate builds one actual ggml-cuda TU against that source/ABI and links the frozen DSOs. No compatibility stubs exist in this qualified build. `sha256.json` records the candidate and library paths resolved in GDB.

Two early include/header setup failures and two early loader/setup failures are preserved. A stale-worktree run with a closed-matcher stub is explicitly **NOT QUALIFIED** and is excluded from all results. The coherent final build61321/run77792 receipts are authoritative. A CPU syntax setup failure from mixed root/worktree include paths was also preserved; final scripts use coherent local headers throughout.

The dispatcher accepts only gfx1151, non-split/non-grouped, contiguous 2D F32 operands/output with M24/N2048/K20480 and an actual HC attention/FFN checkpoint weight name. Alpha=1, beta=0, TN; A/B/C/D are HIP_R_32F and compute is HIPBLAS_COMPUTE_32F. FAST_TF32/BF16/16F are not used. Other shapes/types/names follow the original path. The ordinary fallback is `ggml_cuda_op_mul_mat_cublas` → `cublasSgemm(T,N)`.

Actual serving HC mirrors previously discarded tensor names. The accompanying two-line name propagation preserves the checkpoint source name on immutable mirrors; otherwise this conservative helper would never select them. That metadata change creates no tensor, buffer or numerical operation. Its qualified control equivalent is the actual checkpoint name attached to the test's ordinary GGML weight tensor.

## Algorithm, capture and ownership

The helper reuses existing `ctx.f16_lt_handle`; no new registry or context fields. It queries the same 16 heuristics under a 256 MiB preference used by the prior control, but executes **only** solution index7602 when runtime version100202, SUCCESS and zero workspace all match. Missing qualified identity/version falls back. Ordinal3 is the observed position, not the selection rule. It performs no sweep/timing or extra GEMM. The preference is a search cap, not an allocation: matmul receives null workspace and size0.

The qualified identity is solution index **7602**, runtime version **100202**, opaque algorithm FNV64 **5e2fc541c4a84388**, with complete solution/kernel names in gdb.log. This remains opt-in: ordinal/index/name are library-version-specific. The runtime-version/solution-index gate prevents silently selecting a different heuristic ordinal. GDB-resolved library hashes accompany the identity. A future default-enabled path still needs maintained-stager/serving quality qualification; this component is not a full-model quality approval.

First-use capture falls back before heuristic lookup or lazy Lt-handle creation. A normal eligible call caches its choice outside capture; later captured matmul uses the same buffers/stream/choice. The original initialized SGEMM cold-capture fallback passed, followed by three warm captured replays. Descriptors are per-call host objects (matching existing Lt integration), destroyed after enqueue; handle lifetime remains the backend's. The source does not add device scratch or owners. API submission failure is fatal, never replayed over a partially written result; unsupported setup falls back before any Lt submission.

## Actual-weight complete HC control

Only the checkpoint's actual blk.0 HC attention fn/base/scale payloads were extracted, with offsets/types/hashes in weights.json. The 1,966,080-byte fn is native F32[20480,24]. Residual and block activations are deterministic non-dyadic random floats; this is not a real request or language-quality screen.

The ordinary backend graph executes RMS → F32 GEMM → actual HCpre sigmoid/Sinkhorn/working vector → HCpost and collapse. It retains and checks all normalized values,49152 mix coefficients,10,534,912 working/split values,41,943,040 post-state values and10,485,760 collapsed values. All complete outputs pass strict finite/NMSE/maxabs screens. RMS is bit-exact; the F32 GEMM and downstream values are **not bit-exact**:

- Mix: NMSE4.484252e-12, maxabs1.3923645e-4 (maxsignal27.89).
- HCpre working/split: NMSE8.024652e-15, maxabs5.9604645e-7.
- HCpost: NMSE9.071419e-15, maxabs7.1525574e-7.
- Collapse: NMSE7.681110e-15, maxabs5.9604645e-7.
- 64 independent FP64 mix spots: baseline NMSE5.810844e-12; candidate3.185024e-12.

N=1 and2047 and a non-HC name remain bit-exact OFF/ON. Explicit cold capture passes before the first eligible ON call; warm capture replays pass. Actual weights remain unchanged.

Baseline and candidate held identical1,738,805,248 booked bytes, including a separately identified1 GiB opaque platform allowance inside the3 GiB test bank. Peak1,906,692,096 includes temporary guard graphs. No Lt device workspace was allocated. All tracked physical charges refunded after actual backend teardown. This proves the component's accounting, not a full-model401408-capacity admission or an absence of all opaque library allocations.

## Matched timing and limits

The final ABBA windows time the **whole synchronous GGML graph**, including host descriptor/API overhead: each window averages seven executions after two warmups. These are wall-clock results, not isolated HIP events.

The first coherent run measured9.803770→9.070800 ms (1.0808×). The second guard-qualified run measured9.76335→9.03909 ms (1.0801×). The final strict solution/runtime-gated rerun measured10.109580→9.784792 ms (1.0332×), with overlapping windows (baseline10.21594/10.00322; candidate9.55723/10.01235). All runs select the same solution and preserve identical numerical results. Do not present the earlier8% result as a robust gain: the final gain is only about0.325 ms per tested complete HC graph, and ranges overlap. No thermal or clock causal claim is established. This is substantially smaller than the prior isolated-GEMM1.49× result. No serving TPS or full-run savings claim is made. No full checkpoint load/model-quality run was performed or is required to interpret this component control.

Reproduce extraction with `PYTHONPATH=runtime/deps/llama.cpp/gguf-py python3 bench/extract_hc_f32_weights.py MODEL.gguf OUT`; compile/run plans are retained. Builds and tests use the shared exclusive locks; all owned jobs are terminal and locks released.
