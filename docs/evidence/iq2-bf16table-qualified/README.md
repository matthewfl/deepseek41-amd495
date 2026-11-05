# Lossless BF16-table GU: correct, slower, higher measured traffic

One architectural control moves weight conversion/products/BF16 rounding into a per-invocation repack. Each256-weight packet uses128B nibble codes plus64B BF16 tables,192B total. A table stores the original signed base scale times positive magnitudes8,25,43 rounded to BF16; a post-lookup sign XOR preserves negative scales and signed zero. It is the same decoded weight precision, not new quantization. All other expert work, GU geometry, K order, activation edges and corrected Q2 down remain unchanged.

GDB73143 exits normally. All48 experts'1,132,462,080 BF16 weight words agree with canonical CPU decoding; every code/table/padding bit is independently checked and all source F16 scales are finite. Valid signed-code pairs, synthetic grid/sign/subscale/base-scale checks, full113,246,208 hidden BF16 words and41,943,040 final F32 words pass bitwise. The independent6,094,848-case CPU arithmetic proof also verifies sign XOR after rounding. This remains baseline prepared-GGUF weights with captured actual inputs/routes, not authenticated live payload replay.

|Four-window warm median|Original|BF16 table|
|---|---:|---:|
|GU including descriptors, repack and fallback|138.191ms|146.656ms|
|Whole routed FFN|225.130ms|233.817ms|

Classification0.018400ms and packing5.803912ms are independently measured diagnostics, not subtracted from paired totals. Every candidate invocation pays both. The candidate is not integrated; no serving gain is claimed. The baseline in this binary already includes the qualified Q2 packet fix, and should not be compared as if it were the original240ms FFN fixture.

Static gate confirms255 vs253VGPR, same55,296B LDS, private0/spills0/actual scratch0. Weight decoding has no F32 conversion/multiply/software-RNE; GU activation/output epilogue remains unchanged. Whole-body5537 vs7311 static instructions is not a dynamic-rate or latency claim. The offline full-valid K64 audit estimates611 versus840 VALU encodings including64WMMA in each;456 selector/decode encodings remain versus704 originally. Removing FP operations does not make selector construction free.

## Counter discriminator

Two bounded GCEA passes26097 completed0 with all correctness gates retained. Byte pass records two hardware events; stall pass uses its own ALWAYS denominator. First two iterations per kernel include an explicit baseline BIG/SMALL pair, then candidate classification/repack/hot/cold-BIG/SMALL. Exact dispatch IDs and kernel names are in summary.json and raw CSVs. The second hot dispatch217 is a timing warmup and is EXCLUDED from stage sums. Initial pack121/122 prepares oracle data and is also excluded.

|Matched complete GU stage|Read requests ×32|Write requests ×32|Profiled dispatch sum|
|---|---:|---:|---:|
|Original173/174|12.263GB|0.264GB|159.394ms|
|Candidate178–182, including pack|27.932GB|1.096GB|173.361ms|

These instrumented times are separate from warm medians. Candidate hot kernel180 alone requests20.999GB reads+0.160GB writes in96.596ms (~217.4GB/s READ requests). Its separate-pass SARB stall ratio is1.281%, versus0.573% for original BIG. The calibrated monotonic streaming read reference gave240.45GB/s and59.82%SARB stall. Consequently neither near-reference request throughput nor low SARB stall proves physical DRAM saturation or a universal hardware ceiling. Original BIG includes cold experts and cannot be treated as a matched hot-only kernel; do not derive hot baseline by subtracting separately run fallback counters.

The profile establishes that this representation increases complete-stage measured read requests2.278×, despite fewer arithmetic instructions. The new hot packet's logical encoded tile coverage is4.972GB, with additional activation reads and possible cacheline/reuse amplification; it is not valid to equate encoded bytes alone with21GB. Next source discriminator is cacheline/coalescing analysis of the row-major192B record versus a consumer-aligned layout, before any new kernel or selector tuning. Original IQ2 SOA's small result is not assumed to apply: that path retained its expensive arithmetic, while this one explicitly changed the memory/compute tradeoff.

New packed owner849,346,560B remains allocated in both arms alongside original weights. Diagnostic owners are not a production admission proof. No full-model startup, memory-policy/precision/power change or production configuration change. The verified four-stream128K HTTP baseline remains401.849TPS;1000TPS is not achieved.
