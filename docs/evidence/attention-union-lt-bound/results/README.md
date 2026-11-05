# Qualified union Lt compute bound: no material opportunity demonstrated

Compile40596, normal GDB9677 and kernel-trace60685 all exited0 under exclusive shared flock. All12 actual64K fixed-disjoint-pair histograms completed. Every selected score/PV output was finite;32 independent FP64 dots per bucket pass (observed errors about1e-7). F16 operands/F32 accumulation and output are unchanged; random P is an independent resident F16 input, not the result of actual softmax. Up to8 supported heuristics per bucket/op were compared with2warmups/3event samples; every returned index/workspace/timing and chosen result is retained in `gdb.log`. This is not an all-algorithm or tile sweep.

|Compute-only metric,512queries/window|Result|
|---|---:|
|Whole set QK+PV mean|6.005880ms|
|Range across12 stream/source histograms|5.402280–6.642200ms|
|Issued dot throughput mean|10.6115TF/s|
|Throughput range|9.9318–10.9822TF/s|
|Resident owner range including32MiB workspace|503,742,464–618,659,840B|

Current full-run QK/PV family census gives a **nonmatched**512-query proxy5.653485ms (all histories/source families averaged). Thus even this adapter-free control is similar/slower on average, rather than the required approximately2× component improvement. The best window's small advantage is not an attention win: union building, actual gather, masks, softmax, score gather/P scatter, Q/RoPE pack and admission are excluded. No meaningful whole-attention gain or production integration is supported by this result.

The kernel trace verifies7878 matrix-family Tensile dispatches and one initialization fill, not an unexpected scalar GEMM fallback. Actual names carry `MI16x16x1`, `ISA1151`, wave32; selected final sets include `MT96x32x32` (QK) and `MT96x96x32`/`MT64x96x32` (PV), with recorded grids/registers/LDS in receipt. The same bounded heuristic procedure reran under tracing and may choose a different close solution; profiler durations are not the performance evidence. Installed codeobjects use compressed `CCOB` representation and direct objdump rejected them, so no instruction-level native-WMMA assertion is made solely from names.

This closes the **existing bounded Lt library route for actual64K group-two unions** as a major gain candidate. It does not prove a physical hardware ceiling or reject a new custom sparse-GEMM algorithm. Actual128K payloads were not available, no model was loaded, no kernel or production policy changed, and no further tuning was attempted. Raw trace remains at the receipt artifact path with SHA256; concise final-dispatch/resources and full kernel census are retained.
