# Fixed external Q_B operand-delivery control

**Correct but slower; closed without integration.** The unmodified upstream
BF16-input/F32-accumulator Q_B configuration passes the existing adapter oracles,
but raw GEMM and complete adapter both lose to the paired rocBLAS control.
The qualified untraced server baseline remains569.632TPS.

| Arm | Raw GEMM ms | Useful TF/s | Complete adapter ms |
| --- | ---: | ---: | ---: |
| rocBLAS |6.68361|25.704|8.98211|
| Preselected Lt1078 |7.02123|24.468|9.11184|
| Fixed external Q_B |8.41777|20.409|11.88217|

Complete best-vendor/external ratio is0.75593x, failing the1.20x gate. Every
external complete-operation window is slower than every rocBLAS window. This
is not just the extra cast: raw external GEMM is slower too. No new geometry,
layout, epilogue variant, ATT capture or model run follows this fixed negative.

## Why this was a distinct bounded control

The prior output-B experiment closes its256×192K64/512-thread configuration,
not this128×96K64/256-thread Q_B configuration. The original source-gate policy
stopped Q_B after output-B lost, and that experiment remained stopped. This
later Q_B-specific decision uses its retained production ATT evidence of operand
readiness/LDS-publication waits and a newly checked alternative resource/schedule:
120logical VGPRs,31SGPRs,32,256B LDS, zero private storage or spills. Source
configuration is fixed by the same pinned upstream nearest-shape selection,
not retuned after seeing a result. The one-second compile demonstrates eight
128-bit next-operand loads interleaved before/after the first0/1/2/3 WMMA in the
24-WMMA steady K64 body. It uses actual BF16-input/F32-accumulation instructions.

Lower resources and explicit load interleaving were enough to justify a single
comparison, not to predict higher achieved occupancy or throughput. The negative
result prevents adopting those source properties as a performance explanation.
The production ATT's SDK256-VGPR field is not directly subtracted from this
logical120 field to claim an occupancy multiplier.

## Work, arithmetic and complete costs

M32768,N2048,K1280 gives171.79869184 usefulGF. The fixed N96 tile issues2112
columns,3.125% padding and177.16740096GF. Row-major weights, column-major input
and column-major output match existing bytes; no free transpose/reencoding.
The upstream F32-output scratch is268,435,456B plus512guard bytes. The adapter
charges original MXFP8→BF16 weight decode, F32→BF16 input conversion, GEMM,
extra F32→BF16 result rounding, and the same BF16→F32 graph-result promotion.
F32 accumulation is retained; published16-bit-accumulator rates are inapplicable.

The source is pinned to MIT
[adelj88/rocm_wmma_gemm](https://github.com/adelj88/rocm_wmma_gemm/tree/ea3aa74fc984b9d1ef7c48b86cdcc45c93b732b2).
The existing license/NOTICE remains applicable. Only a wrapper and fixture
selection change; upstream headers are unmodified.

## Qualification and timing scope

Before and after timing, all67,108,864 output words pass finite/full-NMSE checks
against rocBLAS and64independent FP64 spots from the actual BF16 operands. Full
NMSE is5.18518e-10 and maxabs0.001953125; FP64 NMSE including BF16 rounding is
2.92703e-6, below the unchanged1e-5 gate. Equal error summaries are not claimed
as direct external/Lt bitwise equality. Scratch guards and original/converted
operand immutability checks pass. Source operands are synthetic, with the
maintained MXFP8/BF16 boundaries, not model-captured activations.

The shared GPU lock is held; the serving service is inactive. GDB exits normally
with coherent7.14 HIP/HSA/rocBLAS/Lt mappings. No power policy changes. Thirty
seconds of three-arm complete-operation warmup precedes three raw and six
complete windows per arm with rotating order. Windows target600ms by estimated
repeat counts; actual totals are retained rather than falsely asserting a600ms
minimum. Sensor records are read-only filtered firmware values, not exact
active-cycle integrals. No serving TPS or hardware roof is inferred.

## Larger fusion and upstream refresh

The accompanying [projection/attention tiling gate](../../design/qb-attention-fusion-tiling-gate.md)
prices the reuse lost by naively joining the two kernels: dense projection reuses
weights across queries while the current attention CTA reuses KV across64heads.
A macro-kernel must solve that ownership conflict rather than assume both forms
of reuse survive. No such rewrite is started from store-count savings alone.

The bounded upstream refresh finds only three libstrix commits since the prior
pin: Docker/cache/recipe and documentation changes, with no csrc kernel delta.
[Latest inspected revision](https://github.com/asf0/libstrix/commit/4f1c06f55d520c734a66101e8c31fc5dd9dedeb3)
is fetched without changing the cached checkout. External WMMA HEAD remains the
existing tested pin. This does not exhaust all upstream projects or establish
that no faster implementation exists.

## Reproduce

Use `bench/prepare_external_wmma_qb_compile.py --output NEW` and
`bench/analyze_external_wmma_qb_compile.py DEVICE_DIRECTORY`. Then
`bench/prepare_external_wmma_qb_host.py --device DEVICE_DIRECTORY --output NEW`
prepares the fixed coherent-runtime host control. Its generated `run.py --run
--artifact HOST_DIRECTORY` executes under the shared lock; review pins/gates
before running. `bench/analyze_external_wmma_qb.py` analyzes saved output offline.
The raw directories are `~/.cache/ds41-runs/external-wmma-qb-source-v1/` and
`~/.cache/ds41-runs/external-wmma-qb-v1/`. No binary/model bytes are committed.
