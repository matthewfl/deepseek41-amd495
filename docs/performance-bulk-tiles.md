# Bulk FFN descriptor tile experiment

The bulk FFN now selects its existing BN128 tile at 65 routed rows per expert,
previously 128. Counts 65--127 replace two BN64 tiles with one BN128 tile.
The padded row count stays 128, while each weight tile is decoded/read once
instead of twice. Counts below 65 and at least 128 retain their prior schedule.
The gate/up large kernel already uses the paired BM128 implementation; enabling
that implementation again would not be an additional optimization.

There is no weight codec, BF16 boundary, routing arithmetic, persistent storage,
workspace admission, stream or expert-reader lifecycle change. Both descriptor
classes retain their existing workspace upper bounds. A reserved internal
operator parameter permits the standalone synthetic probe to compare 64, 65, 96
and 128 without creating a runtime/server configuration option. Zero selects 65.
Threshold 64 is deliberately not the production policy: an expert receiving
exactly 64 routes would gain padded arithmetic without avoiding a weight load.

## Synthetic component evidence

Measurements on AMD495/gfx1151, 2026-10-21, use the complete `DS41_BULK_FFN`
operator with D=5120, H=2304, E=384, T=3072 and six routes. Compact IQ2_XXS gate/up
and Q2_K down weights occupy separately allocated resident expert addresses.
Expert payload values are identical across experts; this isolates tile behavior
and is not a quality test or a substitute for varied expert/version ownership
fixtures. Inputs are deterministic F32 values. The sixth route has zero weight,
which the operator retains in its routing schedule. No model/server was loaded.

Each policy receives two warmups and 15 timed samples. Samples interleave the
four policies with a rotating order and synchronize each complete graph
execution. Allocation, upload, output comparison and the CPU oracle are outside
the timing. The shared GPU lock is held, with no tracing enabled.

| Route distribution | Tiles, 128 -> 65 | Median ms, 128 | Median ms, 65 | Reduction |
| --- | ---: | ---: | ---: | ---: |
| Uniform all 384 experts (48 rows/expert) | 384 -> 384 | 133.721 | 134.241 | identical schedule; +0.4% timing noise |
| Moderate skew (48 experts at 96 rows) | 336 -> 288 | 124.420 | 115.382 | 7.3% |
| 192 active experts (96 rows/expert) | 384 -> 192 | 131.758 | 96.439 | 26.8% |
| 256 active experts (72 rows/expert) | 512 -> 256 | 146.077 | 107.672 | 26.3% |

Threshold 96 misses the 72-row case: its median was 146.811 ms. Threshold 64
performs similarly to 65 in these cases but unnecessarily widens exactly-64-row
experts. Thus 65 is the useful boundary, rather than a general request to make
all expert tiles wider.

All full outputs from thresholds 64/65/96/128 were bit-identical. An independent
CPU oracle decodes compact weights, applies the bulk BF16 weight/input/hidden
boundaries, evaluates gate/up/SiLU/down, then route weighting and shared combine
for the first, middle and final token. At T=3072 the oracle NMSE was 4.06e-8 and
maximum absolute error 0.00490 against peak 16.26, satisfying NMSE <1e-5 and error
<1% of peak.

An earlier T=1023 run compared 128/64/96 with 15 interleaved samples. Uniform,
moderate-skew and 192-active distributions had every expert below 65 routes,
so the schedules remain identical under 65 as well. Old/new medians were
102.143/101.757, 62.437/62.421 and 53.145/53.145 ms. Oracle NMSE was 1.52e-7 and
maximum error 0.0080 against peak 15.40.

The existing mixed native/compact fixture separately checks production widths
D=5120/H=2304 with eight experts and either 72 or 96 rows/expert. Each policy
passes its sampled differential numerical screen against the existing adaptive
operator. These are means of five complete operator executions, sequential
policy batches; the larger interleaved experiment above is the main timing
qualification.

| Rows/expert / codec | Mean ms, 128 | Mean ms, 65 | Differential NMSE |
| --- | ---: | ---: | ---: |
| 72 / native FP4 | 10.575 | 7.093 | 1.02e-7 |
| 72 / compact | 5.240 | 3.857 | 1.34e-4 |
| 72 / mixed | 7.862 | 5.741 | 1.22e-4 |
| 96 / native FP4 | 10.806 | 7.716 | 9.56e-8 |
| 96 / compact | 5.753 | 4.435 | 1.21e-4 |
| 96 / mixed | 8.194 | 6.272 | 1.16e-4 |

These NMSE values are unchanged across policies. Compact bulk and adaptive
operators deliberately have different established BF16/Q8 boundaries; the
independent decoded bulk CPU oracle above supplies the tighter arithmetic check.
The default-policy D=H=256/T=128 mixed fixture also passes all codec scenarios.

Timing noise is visible even for unchanged schedules. Earlier noninterleaved
batches varied by roughly 15%; the interleaved uniform control above varies by
less than 1% between policy medians. Actual model routing histograms have not
been captured. These component measurements establish an opportunity for medium
expert counts, not a predicted whole-prompt saving or proof of 500 TPS. A normal,
fully resident complete64K server control remains required.

An initial D=5120/H=2048/E=256 exploratory run is excluded from these results
because its topology differs from the model.

## Reproduction

Build the optional benchmark target with `DS41_BUILD_BENCHMARKS=ON`:

```sh
cmake --build build/server --target ds41-bench-bulk-tiles -j32
flock ~/.cache/ds41-gpu.lock build/server/ds41-bench-bulk-tiles 5120 2304 3072 384 15
```

The optional fourth argument of `ds41-gpu-bulk-ffn` selects a test-only threshold;
`-1` checks 128, 65 and 96. No argument preserves the production policy:

```sh
flock ~/.cache/ds41-gpu.lock build/server/ds41-gpu-bulk-ffn 5120 2304 96 -1
flock ~/.cache/ds41-gpu.lock build/server/ds41-gpu-bulk-ffn 5120 2304 128 -1
```

Raw local evidence is in `~/.cache/ds41-runs/prefill-tiles-20261021/`, principally
`final-interleaved-3072.log`, `interleaved-1023.log`,
`final-production-width-72routes.log`, `final-production-width-96routes.log`,
`final-default-small.log` and `backend.sha256`.
The isolated implementation workspace is
`~/.cache/ds41-worktrees/prefill-tiles/`. Its final build recompiled `mmb.cu` and
linked an isolated HIP backend against unchanged backend objects from source
commit `035bff5`; the root build outputs were not modified.

## Direct vendor FFN comparison

A subsequent model-free screen compared this policy with hipBLAS and tuned
hipBLASLt at 5,120→2,304→5,120, 384 compact experts and top-6 routing, using
3,072/1,023 tokens and roughly 48/72/96/128 rows per active expert. Vendor totals
include bounded BF16 decoding, input gather/rounding, GEMMs, clamp/SiLU/multiply,
BF16 intermediate rounding, scatter and route combination. Gate/up/down GEMMs
retain F32 outputs and accumulation; there is no additional BF16 output boundary.

Across eight cases, tuned hipBLASLt took **2.52–3.57×** the fused operator's total
time; hipBLAS took **7.67–9.20×**. All nine applicable algorithms enumerated by
the installed Lt library were timed, with a 256 MiB workspace limit. The local
grouped API offered no algorithms for the required BF16/F32 configuration;
measured results use strided-batched groups of eight experts. The vendor path
uses a 566,231,040-byte decoded cache rather than expanding all experts. It
also benefits from synthetic routing that omits a general histogram/sort.
Independent CPU arithmetic checks passed; the largest Lt/native NMSE was
2.51e-9. This covers compact experts and these layouts, not every possible vendor
packing scheme or mixed native-FP4 configuration. No vendor integration is
justified by these measurements. Source, raw logs, memory accounting and timing
limitations are retained in `~/.cache/ds41-runs/ffn-vendor/report.md`.

## Rejected mixed BN128/BN64 tails

A model-free follow-up tested splitting 129–192 routed rows into one BN128
and one BN64 tile. The existing descriptors support this: BN64 tile index 2
starts at row 128. The same rule can append a short tail after further full
BN128 tiles, without changing kernels, codecs, arithmetic or workspace bounds.
An exhaustive CPU planner check covered 0–524,288 rows and exact descriptor
coverage at the boundary cases. This experiment is **not integrated**.

At D=5120/H=2304 with compact experts and uniform routing, the complete operator
became slower despite reducing padded rows by 25%. Each policy received two
warmups and 15 interleaved, rotating-order samples under the shared GPU lock.
The control explicitly selects the existing threshold-65 schedule; the candidate
uses the same kernels with mixed descriptor classes.

| Active experts | Rows/expert | Existing median ms | Mixed-tail median ms |
| --- | ---: | ---: | ---: |
| 12 | 129 | 10.103 | 10.324 |
| 12 | 144 | 10.370 | 10.685 |
| 12 | 160 | 11.072 | 11.380 |
| 12 | 192 | 12.164 | 12.428 |
| 12 | 193 (unchanged schedule) | 12.369 | 12.373 |
| 12 | 256 (unchanged schedule) | 14.287 | 14.369 |
| 96 | 129 | 88.590 | 89.469 |
| 96 | 144 | 77.529 | 80.388 |

All complete outputs were bit-identical across policies. The independent decoded
BF16 CPU oracle passed for each completed case. Inputs and compact payloads use
deterministic random data; experts have separate resident addresses but identical
payload values. These results reject this schedule for the tested compact path;
no native-FP4 or full-model performance claim follows. The remaining saturated
cases were stopped after the negative results, and the incomplete log is retained.

Source patch, exact build commands, binary hashes and raw logs are preserved in
`~/.cache/ds41-runs/bulk-mixed-tail/`. The isolated backend changes only `mmb.cu`
against unchanged root backend objects. The smaller BN64 gate/up kernel can
consume the saved padded work; no production policy change is justified here.

## Follow-up matmul screen, 2026-10-22

Two model-free hypotheses were tested at the production D=5120/H=2304,
T=3072/E=384/top-6 dimensions. Neither is enabled in the runtime.

The first widened the small-tile fused IQ2 gate/up operator from BM64/BN64
to BM128/BN64. This reuses each activation tile across twice as many output
features, but increases the LDS/register footprint. In the first complete
screen, the uniform case increased from 134.33 to 141.65 ms and the moderately
skewed case from 105.74 to 117.97 ms. Other distributions included unchanged
large-tile schedules and timing drift. This did not establish a useful
improvement and the change was removed.

The second reused the three IQ2_XXS grid magnitudes, 8/25/43. Instead of eight
separate BF16 conversions per decoded eight-weight grid, it computed three
rounded magnitudes and selected their BF16 bits, applying signs with XOR.
An exhaustive CPU arithmetic check passed **6,094,848** finite signed
half-scale × local-scale × magnitude × sign combinations. GPU full-operator
checks retained the existing sampled CPU oracle error (NMSE 4.05e-8, maximum
absolute error 0.00490), and all four tile policies matched each other exactly.
These checks establish the transformation's arithmetic plausibility, not a
full-model quality or cross-backend bitwise qualification.

The preliminary uniform result appeared to improve from 134.33 to 124.28 ms,
but a repeated baseline reached 123.29 ms. Other distributions were mixed,
and CPU build activity overlapped part of the final control. Consequently,
these sequential runs **do not establish a speedup**; the apparent initial
gain is insufficient evidence for integration. No throughput improvement is
claimed. The candidate source was removed rather than adding a marginal,
unqualified runtime path.

These were complete-operator probes, not isolated GEMM issue-rate measurements.
They used deterministic random compact weights at separate resident expert
addresses, the existing four routing distributions, GPU exclusion through
`~/.cache/ds41-gpu.lock`, and no full-model load. The first screens used three
timed samples per policy; the decoder and repeated control used five, after
two warmups. Allocation, CPU checking and output readback were excluded.
Future experiments need interleaved baseline/candidate measurements without
compilation or other CPU load before treating a small difference as real.

Raw logs, the rejected decoder patch, isolated backend objects/libraries,
compile/link arguments and arithmetic checker are preserved in
`~/.cache/ds41-runs/matmul-bulk/`. This screen does not rule out a different
fused dataflow or a larger matmul improvement; it rules out claiming that
these particular preliminary changes already supply one.
