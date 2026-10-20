# Mixed resident expert FFN integration boundary

`native/ds41_mixed_ffn.cuh` implements one whole one-token MoE FFN call across
six GPU-selected experts. It is intended for a dedicated engine FFN operation,
not insertion of a whole FFN inside an existing projection operation.

Inputs: F32 token `[dim]`, I32 GPU route IDs `[6]`, F32 route weights `[6]`,
uint64 GPU source address table `[6,experts]` (projection-major), uint8 composite
format table `[experts]`. Output: F32 route contributions `[6,dim]` with an
explicit output stride in float elements. Every contribution is already weighted.
The parent engine sums these routes and adds the shared expert; it must skip
its previous global route-weight multiplication.

Composite16 is IQ2_XXS gate/up plus Q2_K down. Its pointer rows0/1/2 are
corresponding compact payloads; rows3/4/5 are unused. Composite4 is canonical
native FP4: rows0/1/2 are packed w1/w3/w2 and rows3/4/5 are their E8M0 scale
arrays. One immutable expert version owns all six addresses plus the format.
Publish addresses and format together between complete graph invocations and
transactions, only after upload completion. Retain every old payload until prior
GPU execution and speculative replay retire.

The compact path preserves F32 projection/hidden arithmetic, Q8_1 activation
quantization and original ggml IQ2/Q2_K dot products. It applies the existing
DeepSeek SwiGLU clamp, then quantizes the unweighted hidden vector for down and
applies routing to the final F32 down output, matching legacy engine routing
location. The native path preserves official BF16/FP8-per32 activation boundaries,
BF16 projection/hidden storage and applies routing before hidden/down quantization.
Thus both outputs are weighted, but arithmetic differs explicitly by format.
The compact path is experimental and does not acquire quality approval merely
because its codec kernel/reference comparisons pass.

`Workspace` contains ten caller-owned device pointers. Alternatively call
`workspace_bytes(dim,inter,routes)` and `workspace_from_buffer` for a single
16-byte-aligned allocation. For5120/2304/6 it requires314,464bytes. No hidden
allocation, CPU route readback, disk read or synchronization occurs in launch.
Root engine admission still must ensure every expert has a resident executable
version and enough pinned memory/physical reserve for this scratch and graph state.

Compact hidden slots belonging to native experts are explicitly zeroed before
all-row Q8 quantization. Projection buffers can contain NaNs from prior use;
the format branch avoids reading those slots. Invalid route IDs or unsupported
formats produce visible NaN route outputs instead of silently dropping an expert.
The descriptor owner must still reject absent payload pointers before publication.

The standalone fixture covers zero/one/six hot experts, unique/permuted/repeated
GPU route IDs, codec-only scalar CPU references for compact paths, canonical
NativeExpert references for hot paths and graph replay. Full physical geometry
uses duplicated encoded row patterns with six distinct allocations, avoiding full
checkpoint loads or oversized quantization jobs. Its throughput is an operator
measurement, not end-to-end model TPS. Validation results are recorded separately.

## Measured qualification

The synthetic256/256 full-FFN fixture passes all zero/one/six hot cases with
unique/permuted routes and duplicated routes. Compact output versus raw-codec
CPU arithmetic has maximum NMSE1.06e-13; native output versus NativeExpertModule
is exactly equal on these cases. HIP graph replay is exact for every case and
all output padding remains unchanged. The initial fixture failure was an oracle
mistake: routing was accidentally applied both before and after down during
transition to the legacy compact routing contract. That failed record is retained;
no GPU kernel or tolerance was changed to hide it.

One20-sample graph replay timing screen at5120/2304 with six physically distinct
expert allocations gives:

| Hot native experts among six selected | Complete mixed FFN median GPU ms | 40-layer arithmetic sum ms |
| --- | ---: | ---: |
| 0 | 0.46322 | 18.53 |
| 1 | 0.60902 | 24.36 |
| 6 | 0.90730 | 36.29 |

This includes compact/native dispatch and all associated activation quantization,
SwiGLU, routing and conversion kernels, even when one format's lanes are absent.
The payloads repeat small encoded row patterns into full distinct allocations,
so the screen avoids a whole model load or large CPU conversion. It validates
finite results and graph replay at full physical geometry; full-size numerical
quality and real engine throughput remain separate requirements. These per-layer
sums leave a plausible fraction of a100ms decode budget for other operations,
but neither prove10TPS nor model quality.

Evidence: `records/mixed-resident-ffn.log`,
`records/mixed-resident-ffn-full-geometry.log`, and preserved
`records/mixed-resident-ffn-oracle-routing-error.log`. The earlier queued fixture
was cancelled before launch while the root64K engine baseline held the shared
GPU lock; it is recorded separately and is not a failed runtime result.

Reproduce after building a new versioned probe binary with
`scripts/build-mixed-ffn-probe.sh`, then run under the common GPU lock with
`scripts/native-python.sh experiments/check_mixed_resident_ffn.py` (add
`--full-geometry` for the bounded geometry screen). Use
`DS41_MIXED_PROBE_LIBRARY` to point the fixture at the chosen unique binary.
