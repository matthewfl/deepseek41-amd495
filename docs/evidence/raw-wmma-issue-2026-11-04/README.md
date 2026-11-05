# Register-only WMMA issue reference

No libraries, model changes, new GEMM engine, or precision-policy changes. gfx1151, existing unchanged power policy. One nonblocking exclusive GPU-lock window, gdb normal exit. Each type runs160 blocks x128threads, eight independent accumulator vectors perwave,4096 iterations. Each inner loop has exactly eight respective WMMA instructions; distinct initial seeds prevent accumulator merging. Global dynamic input loaded before loop; every output stored and fully checked against16*4096+seed. All1,310,720 outputs/type exact. All-ones matrix operands are representable in BF16/I8/I4; no I32 overflow or F32 integer-rounding loss.

| Type | Mean ms | Sustained operations/s | Repeats |
|---|---:|---:|---:|
| BF16/F32 |3.80590231|45.14006872 TF/s|158|
| I8/I32 |3.60968999|47.59375247 TOPS|167|
| I4/I32 |1.95157393|88.03083969 TOPS|308|

Each event sum >=600ms. Operations =160*(128/32)*8*4096*8192 per launch. Includes launch/input/output overhead, excludes setup and validation. ISA attached proves eight independent live WMMA destinations, retained loop, no LDS/private segment; VGPR counts73/69/67. Inputs/outputs outside loop, no tile memory traffic or scale reduction inside loop. This measures achievable instruction issue with plentiful independent accumulation, NOT a full GEMM bandwidth/codec ceiling, model TPS, or universal peak. No clock/power telemetry recorded in this short run; exact cross-type clock equality unverified.

I8 is1.054x BF16 and I4 is1.950x BF16. Consistent with [AMD RDNA3 dense WMMA documentation](https://rocm-handbook.amd.com/projects/amd-rocm-optimization-guide/en/develop/compiler-builtins/rdna/rdna3-dense-wmma-builtins.html): BF16 and I8 share instruction throughput, I4 has twice the listed issue throughput. Library BF16~24TF/s therefore leaves substantial algorithm/data-movement overhead relative to this register-only reference. This does not show any existing model format can use I4 without scale/accuracy costs.

Source bench/raw_wmma_issue.cpp; run.sh records exact compile/link/gdb commands. Main runtime untouched. To reproduce use flock -n ~/.cache/ds41-gpu.lock bash run.sh, after adjusting repository/cache absolute paths if necessary.
