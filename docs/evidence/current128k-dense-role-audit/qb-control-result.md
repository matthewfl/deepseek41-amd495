# Actual-GGML Q_B control result and correction

Root executed the unchanged frozen binary under SDK kernel trace, terminal0. All67,108,864 F32 output elements equal the independent canonical BF16 GemmEx reference bitwise;64 FP64 decoded-weight/BF16-activation samples have zero BF16-rounded error. No tuning or numerical-policy changes.

|Dispatch|Operation|Kernel interval ms|
|---|---|---:|
|3|MXFP8 weight→BF16|1.385800|
|4|F32 activation→BF16|0.115200|
|5|actual GGML Q_B GemmEx|6.597642|
|6|BF16 output→F32|1.771841|
|7|later direct BF16 reference GemmEx|6.142482|

The actual op's kernel-interval sum is9.870483ms; this excludes host gaps and is not a sustained paired performance comparison. GEMM useful171.798692GF /6.597642ms =26.0394TF/s. The later reference benefits from different execution/cache order; its0.455ms difference is not an API speedup claim.

**Correction:** exact string comparison confirms dispatch5 and7 match ALL FOUR selected real-serving Q_B samples: band0 dispatch13330, band65536 dispatch1007090, band126976 dispatch1938530, middle layer14 dispatch1016007. All are SIA1/SU32/SUM0/SUS256/MKFGSU256, not SIA3/SUM256. The previous prose was incorrect; raw role receipts always retained the right strings. No API/algorithm mismatch needs explaining in these samples. Do not identify roles from a truncated suffix or confuse SUM with SUS/MKFGSU.

Root's existing GCEA geometry control (docs/evidence/dense-qb-stage-counters) therefore has the same selected kernel implementation, not merely the same dimensions:589.6MB reads/134.2MB writes,6.654ms,108.8GB/s counter-interval total. This is still a model-free working-set/cache/power context, not a direct measurement of serving Q_B DDR traffic. Actual graph inputs/outputs report device memory; reference buffers are4096-aligned. Transient converted scratch pointers and admitted serving backing were not captured, so no assertion about them follows from tensor pointer alignment. Source proof ordinary GemmEx stands.

Raw trace/log: ~/.cache/ds41-runs/ggml-qb2048/{trace/actual_kernel_trace.csv,trace-driver.log}. JSON includes trace hash, full kernel names and explicit serving matches. No additional GPU test is proposed by this receipt.

## Actual-GGML GCEA follow-up

Root counter session86588 completed normally with full correctness checks. Exactly dispatch5 selected, grid32768×16, workgroup128, LDS51200B, VGPR256, scratch0. Read18,639,775×32=596,472,800B; write4,183,019×32=133,856,608B; same-pass6.737840ms =>108.392GB/s requests and25.498TF/s useful. Prior direct fixture589.619MB/134.218MB/6.654ms is close, not a paired performance comparison. Both use the exact selected serving Q_B full symbol. Actual reads exceed89.129MB one-pass minimum but are far below2684.355MB logical MT128 retiled reads, demonstrating cache/reuse effects in this control. Counter provenance still does not establish physical DDR equivalence or every serving role's traffic; no global extrapolation.
