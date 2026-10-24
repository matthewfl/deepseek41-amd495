# Rejected AVX512VBMI2 sparse payload compression

CPU-only prototype uses runtime CPUID for avx512vbmi2/bw/vl and a target-attribute helper with masked byte compress-store. It preserves the existing SSE2 bitmap and reversible serialization format, replacing only scalar ctz gathering. Portable fallback remains. Complete scalar-oracle streams match for 10000 pairs of zero/dense/sparse/random blocks and boundary/tail cases; six-slot hit/mismatch checks also pass.

Current SSE2+ctz versus prototype, rotated 31-sample medians:

| Nodes | Match | SSE2 ms | VBMI2 ms |
|---:|---|---:|---:|
|5000|hit|.392720|.389540|
|5000|miss|.391320|.387490|
|7000|hit|.542110|.545710|
|7000|miss|.540481|.543201|

This is synthetic 5K/7K metadata using the actual shared codec helper and current 2KiB comparison buffer, not a whole-model measurement. Gains are only a few microseconds and reverse at 7K. Reject production integration; no further variants planned. No GPU or full model was run. The prototype header is retained here as evidence only; active production code is unchanged.
