# Complete task-specific 131200-context/four-slot metadata sizing

**Both2048 and4096 diagnostic sizing profiles pass.** At4096, complete current execution floor15,794,520,064B plus fixed workspace1,776,361,472B totals17,570,881,536B. This is949,411,840B LESS mandatory memory than maintained401408/2048's18,520,293,376B. The8GiB host guard and full compact baseline remain unchanged. No production runtime admission or throughput result is claimed.

Private diagnostic branch only. Production profile/coordinator guards and serving configuration are unchanged. No model weights, tensor payloads, graph execution or numerical GPU commands were issued. Real gfx1151 device discovery/property reads and backend allocation/pool-size policy were used after parent released the GPU; each invocation held the shared GPU flock. Host compilation was sequential. The unchanged current production HIP DSO is pinned at `02bcab3fbd4aaf120c1c37671a86a0238f11869e8fd08514f091f8cc09ed438c`; all four GGML libraries were privately copied, with SONAME symlinks and CPU `ldd -r` resolution checks. See runtime-pins.json and ldd-r.log.

Actual benchmark environment is preserved except LD_LIBRARY_PATH points to these current pinned libraries, replacing the historical benchmark's frozen libraries. Model/catalog metadata is authenticated by PreparedModelDescriptors. Compile-only diagnostic macro extends exactly the extra metadata profiles; ordinary builds retain existing guards. This does not qualify4096 runtime phase handoff, preflight, ownership, numerics or production admission.

## Current complete ownership results

Both use actual131200 ordinary512 fallback and gathered verifier, independently recomputed. Final original runner session77952 exits0;2048 process23.406s and4096 process24.005s; shared flock released before notifying parent/dense agent.

| Component | Member2048 bytes | Member4096 bytes |
|---|---:|---:|
| Execution floor |11,508,723,712|15,794,520,064|
| Cohort prefill (selected) |7,289,114,624|11,649,298,432|
| Ordinary512 prefill |2,118,197,248|2,118,197,248|
| Selected native |6,152,773,632|10,075,832,320|
| Selected host |668,782,592|1,038,798,848|
| Selected metadata |467,558,400|534,667,264|
| Shared HC |315,265,024|315,265,024|
| Verifier excluding common kernel pool |2,020,429,824|2,020,429,824|
| Kernel pool |541,216,768|466,829,312|
| Engram immutable |520,192|520,192|
| Opaque platform |1,073,741,824|1,073,741,824|
| Opaque replay |268,435,456|268,435,456|
| Conditional canonical phase arena |2,617,647,104|5,238,865,920|
| Packed FFN arena |2,617,647,104|5,235,290,112|
| Packed graph nodes |94|94|
| Packed metadata classes |1|1|
| Packed family cases |8211|16403|

The4096 packed sweep covers all uniform widths6..4096, live member counts1..4 and all model allocation-equivalent classes, not endpoints alone. Actual attention envelope and current ordinary fallback/verifier are included. Cold pool charges use current executing allocation helpers. Diagnostic native totals include the same conditional canonical-phase reuse policy as maintained2048; runtime still must enforce its own per-invocation ceiling before payload allocation.

Fixed workspace independently closes to1,776,361,472B: paged1,700,429,824; checkpoints64,831,488; transport2,711,552; replay signature8,388,608. This is3,458,703,360B less fixed workspace than401408. At the same2048 tier, execution additionally falls1,776,504,832B through the smaller verifier: combined same-tier reduction5,235,208,192B.

For4096, mandatory+unchanged8GiB guard is26,160,816,128B, versus retained actual full-baseline physical-readmission availability30,551,396,352B: historical-conditions headroom4,390,580,224B. Availability changes over time, so this is a matched receipt comparison, not a new live admission. The result supports keeping full baseline and the existing best-loaded adaptive policy; it does not require evicting experts, lowering precision/power or weakening the guard. Native promotions remain governed by the maintained runtime policy.

## Narrow scratch-estimator extension and source proof

The first complete4096 sweep found a genuine estimator coverage gap: `ggml-cuda.cu:7773` rejects activation widths>8192. First rejected node77 is a shared FFN MUL_MAT, weights[5120,2304], activation[5120,16384]. Single-member attention scratch was already complete. Earlier incomplete results are retained in cache and receive no floor credit.

Private `DS41_128K_SIZING_DIAGNOSTIC` code in `graph_kernel_scratch.h` recovers ONLY dense2D contiguous MXFP8-weight shared FFN matrices5120→2304 or2304→5120, F32 activation/storage, default precision, HILOoff, widths8193..16384. Every other node, retained charge and dispatch decision remains from the genuine pinned backend query. If recovered count differs from original unsupported count, the graph stays incomplete.

Executing path `ggml-cuda.cu:2667` calls `ggml_cuda_bf16_blas_sizes` from `pool-sizing.h`, allocating concurrently BF16 decoded weights, BF16 activation and BF16 GEMM output. F32 accumulation and BF16 result boundary remain unchanged. For these wide matrices the MXFP8 vector path (maximum8 columns) cannot apply. Source operands/destination are contiguous2D; no packing scratch is needed. There is one local gfx1151 device, no split-buffer or grouped matrix. The diagnostic reuses that EXACT helper and `ggml_cuda_pool_fragment::add` cold/page-rounding for all three allocations, with checked multiplication/addition.

For EVERY recovered node, an8192-column metadata control is independently passed through the original backend estimator. It must return complete, retained0, and exactly match both helper transient charge and largest request; otherwise sizing throws. This validates the same branch/helper at the established endpoint rather than importing an old fixture scratch total. No backend DSO, execution dispatch or production width guard is changed.

At16384,5120→2304 requests are23,592,960B weights,167,772,160B input,75,497,472B output. Individually rounded cold charges24,772,608 +176,160,768 +79,273,984 =280,207,360B. Down reverses the last two terms and has the same total. At8192 the matched endpoint is152,489,984B. These newly covered requests remain BELOW the existing466,829,312B4096 pool maximum, explaining why completeness changes without increasing that observed maximum. The old partial maximum was not consumed until all missing requests were proven.

## Runtime qualification still required

Actual service integration must add the task-specific context profile without removing401408, coordinator selection,4096 phase-preflight (currently1024/2048), full owner/cancel/survivor/replay and numerical qualification, and physical readmission under current memory. Complete diagnostic sizing is necessary but not equivalent to those lifecycle guarantees. No blanket runtime guard was relaxed here.

Larger packed population enables testing current8192 versus16384 FFN, but supplies no automatic speedup: old BN256 timing predates cached-selector kernels, and common-hot skew previously measured near unity for that geometry. Measure a complete current operator/phase before committing to the serving scheduler change or claiming progress toward1000TPS.

## Reproduction and preserved artifacts

`bench/build_128k_sizing_diagnostic.py` privately compiles current graph-including fixture/startup sizing object using maintained build commands. `bench/run_128k_sizing_diagnostic.py` requires parent GPU-release marker, then acquires shared GPU flock. Cache directory `/home/llm-server/.cache/ds41-runs/profile-128k-sizing-v1` contains binaries, compile commands/logs, failed initial receipts, library pins and final outputs. Final binary SHA256e83304172544a7c59c824522cddcc7f2e7bf5e48328fbe371c28cceba44dddb6. Original runner session77952 and both children terminal0. No GPU work queued after release.


## Retained diagnostic provenance

This receipt was copied from diagnostic commit `f6d0d2d9`, following
`39536107`. Their private compile-time runtime/scratch extensions were **not**
merged into the performance branch or production dispatch. The commits and
`~/ds41-profile-128k-sizing/` retain the complete source and build commands.
The subsequent matched routed-operator timing failed its materiality gate, so
production admission was deliberately left unchanged.
