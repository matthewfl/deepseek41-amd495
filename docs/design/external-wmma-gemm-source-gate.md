# External WMMA GEMM: source gate before any build

Source-only review, no compile or GPU execution. Cached checkout:
`~/.cache/ds41-external/rocm_wmma_gemm`, upstream
[adelj88/rocm_wmma_gemm](https://github.com/adelj88/rocm_wmma_gemm), commit
`ea3aa74fc984b9d1ef7c48b86cdcc45c93b732b2`, MIT. No previous local evidence
references this repository; it is distinct from the closed CK/IREE controls.

## The essential precision distinction

The published tables are **FP16-FP16** benchmarks. The current square report
labels ROCm7.14; the rectangular report labels ROCm10.0. Neither provides a
power/clock history matching this machine's retained54W operating condition.
Their large numbers are not BF16/F32-accumulator evidence for our two shapes.

The source makes output type and accumulator type the same template parameter:
`fragment<T> c_frags` in `kernel/kernel.hpp:191`. The half/half and BF16/BF16
specializations call the16-bit accumulator WMMA instructions. In particular,
`kernel/wmma.hpp:55–64` calls `wmma_bf16_..._bf16` for BF16 output. That changes
our inference arithmetic and is not a permissible substitute for the current
BF16 operands / F32 accumulation / BF16 result contract.

The valid candidate is the existing `float,__hip_bfloat16` path, which calls
`wmma_f32_..._bf16` (`wmma.hpp:76–84`) and writes F32 results. A matched fixture
must then charge the existing F32→BF16 conversion and preserve the BF16→F32
graph result boundary. Do not compare its unrounded F32 output directly as a
production replacement. No new precision policy or epilogue rewrite is proposed.

## A genuinely different operand pipeline

The implementation contains source-level mechanisms worth one discriminator:

- Buffer resource descriptors are built once; raw-buffer vector loads reuse
  them rather than reconstructing flat64-bit addressing in every transaction
  (`kernel/load.hpp:37–116`, `:561–596`).
- The next K tile's A/B global prefetches are divided across the current tile's
  matrix operations, alternating A and B chunks (`kernel.hpp:245–324`).
- Multiple K16 slices use a snake traversal and interleave the next LDS fragment
  refill with matrix operations. WMMA instructions receive explicit temporary
  shader priority (`:326–395`). This is source scheduling intent, not proof of
  successful compiler ordering or less hardware wait.
- Selected configs use a single LDS tile with register-held next data, trading
  two barriers for lower LDS allocation; double-buffer variants use the other
  pipeline branch (`:406–438`).

These differ from merely re-running vendor algorithm selection. Their actual
ISA, registers, spills and occupancy are **unknown until compilation**. The
source's template arrays and `__waves_per_eu__` declarations are not measured
resource utilization. Default builds use `-ffast-math -mcumode`; numerical and
actual code-object gates remain necessary.

## Production-compatible layout, without a free transpose

Our existing operand bytes are A=row-major[M,K], B=column-major[K,N],
C=column-major[M,N]. This exact Arow/Bcol/Ccol combination is supported directly,
without converting the model weights or pretransposing activation panels.
The API is contiguous-only, which matches these batch1 descriptors. Alpha1,
beta0 also matches its C=A*B API.

CPU evaluation of the committed F32-accumulator config selection (closest K,
then M/N, matching `config/generate_config.py:175–235`) gives:

| Actual shape M,N,K | Selected tuned reference | CTA tile M,N,K | Threads | Source LDS | Accumulator F32 words/lane |
|---|---|---|---:|---:|---:|
| outputB5120,2048,8192 |8192,8192,8192|256,192,64|512|64,512B|96|
| Q_B32768,2048,1280 |8192,8192,1024|128,96,64|256|32,256B|48|

Both selected entries have single_buffer1 and k_slices4. OutputB uses128-bit
vector loads/swizzle4; Q_B uses256-bit loads/swizzle8. M and K divide their
CTA dimensions; N requires2112 issued columns versus2048,3.125% column padding.
Boundary/OOB handling must be validated, not inferred solely from the shapes.
These LDS and accumulator counts are source formulas, **not compiled VGPR or
occupancy evidence**. The source has no tuned exact entry for either shape;
this proposal does not authorize a search for one.

## One bounded fixture proposal

If authorized, compile **only the selected F32-accumulator kernel instances**
for these two shapes/layouts, preserving the upstream source and configuration.
Do not invoke its automatic tuner or compile every type/layout. First inspect
ISA for BF16-input/F32-accumulation WMMA, no spills, legal LDS and the promised
partial-prefetch placement. Retain source/config/compiler/device-code hashes.

First execute outputB only, using the frozen existing BF16 operands and
converters. Compare three already identified paths: rocBLAS default, Lt898
and externalF32-GEMM→canonicalBF16-rounding. Use the unchanged exact layout;
charge all candidate-only F32 scratch/output-rounding costs. External F32
scratch is41,943,040B for outputB. If Q_B later qualifies, its extra scratch is
268,435,456B. An explicit F32→BF16 pass additionally reads/writes these result
planes; it is not free even if the raw GEMM is fast.

Before timing: poison/guards, full finite outputs, immutable operands, complete
BF16-result comparison and independent FP64 spots using the exact operand
bytes. Predeclare the existing1e-5NMSE numerical gate; preserve raw differences
and maximum error rather than accepting a failed result through tolerance drift.
Use shared GPU flock/GDB, coherent7.14 math/runtime, unchanged power policy,
30-second warmup, alternating measured windows and read-only clock/power history.
Record raw GEMM and complete adapter times separately. Parent should review
all static gates before GPU execution.

A **>=1.20× complete-adapter improvement against the faster existing path** is
the materiality gate. The direct comparison is against Lt898, not the slower
rocBLAS control. A raw41TF/s claim that disappears after F32 output conversion
fails. Only a correct material outputB win justifies trying the second fixed
Q_B instance. If outputB loses, stop: no layout or tile sweep follows.

Even success here does not establish a full-server gain. OutputB is52.592s of
the instrumented profile. Improving it1.2× saves at most8.765s under the
conditional unchanged-others accounting. Q_B adds55.724s. The architectural
value of a larger win would be a reusable demonstrated operand-delivery engine,
not a claim that these two roles alone close the1000TPS gap.
