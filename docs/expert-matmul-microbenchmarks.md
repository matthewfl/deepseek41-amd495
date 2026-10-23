# Expert matmul screens, 2026-10-22

The compact expert path now fuses its IQ2_XXS gate and up projections with
SwiGLU. It uses the same independently owned gate/up payloads, existing ggml
integer dot products, Q8 activation quantization, accumulation order and
activation function. It removes two GPU launches per FFN evaluation. It does
not create decoded weight caches or change expert residency/publication.
Native FP4 experts continue through their existing implementation.

This improves a meaningful part of decode, but does not establish a twofold
expert FFN speedup or new full-model throughput. Bulk prefill is unchanged.

## Correctness and measurement boundary

The maintained `ds41-gpu-compact-gate-up` fixture compares the new kernel against
the original separate gate projection, up projection and activation. Twelve
cases pass bit for bit: widths of 1–5 tokens, independently allocated gate/up
matrices, compact/native format masking, an out-of-range expert ID, and smaller
supported dimensions. Native-format slots and invalid IDs retain zero compact
hidden activations. The existing adaptive FFN regression remains responsible
for the outer operator, sampling and journal behavior.

A separate model-free A/B probe also compares the complete **routed projection
pipeline**: input quantization, compact and native gate/up/activation, hidden
quantization, down projection and native output conversion. It excludes the
outer shared/residual combination and sampling/journal dispatches. It compares
original and new launchers in one executable, with independent buffers for all
experts. Every output contribution matched bit for bit in all 24 cases.

The timing probe uses the production 5,120 hidden width, 2,304 intermediate
width and six routes/token. It allocates 30 experts and tests disjoint routes
between token rows versus complete overlap. Each result is the median of nine
alternating A/B event-timed samples, with ten pipeline calls per sample. Thus
these are warm synthetic GPU timings, not cold model measurements. Zero-weight
routes are included; input activations are finite and nontrivial. The existing
unfused compact activation did not skip zero routing weights; the fusion keeps
that behavior.

## Routed projection pipeline results

| Token rows | Resident formats | Route overlap | Original ms | Fused ms | Speedup |
|---|---|---:|---:|---:|---:|
| 1 | All compact | Disjoint | 0.5175 | 0.4210 | 1.23× |
| 1 | All compact | Complete | 0.5230 | 0.4063 | 1.29× |
| 2 | All compact | Disjoint | 0.9138 | 0.7840 | 1.17× |
| 3 | All compact | Disjoint | 1.3786 | 1.1810 | 1.17× |
| 3 | All compact | Complete | 1.2196 | 1.0469 | 1.16× |
| 5 | All compact | Disjoint | 2.1104 | 1.8230 | 1.16× |
| 3 | Half native FP4 | Disjoint | 1.8166 | 1.7261 | 1.05× |
| 3 | All native FP4 | Disjoint | 2.3352 | 2.3086 | 1.01× |

Compact here means IQ2_XXS gate/up plus Q2_K down. Native means the canonical
E2M1 FP4 payload and E8M0 scales, retaining BF16 projection boundaries and FP8
activation rounding. Precision and weight encodings are identical between A/B.

An initial isolated gate/up projection screen improved 18-route latency from
0.7417 to 0.5873 ms, and 24-route latency from 0.9639 to 0.7354 ms. The smaller
pipeline gains above are the useful limit on those isolated results. Native
experts receive no matrix multiplication acceleration from this change.

## Alternatives screened and rejected

- **Different GEMV subgroup widths.** Using 16 or 8 lanes/output instead of 32
  did not improve the IQ2 gate/up projection. Q2_K down sometimes improved
  10–15%, but did not address the larger gate/up cost. No new subgroup policy
  was installed from this screen.
- **Native FP4 with BF16 dot2 and FP32 accumulation.** The compiler emits
  `v_dot2_f32_bf16` on gfx1151. A first version scaled/packed each weight pair
  and was 2–4× slower. Moving scale multiplication outside each 32-value dot
  group recovered that loss but supplied no gain: six-route gate/up measured
  0.5435 versus 0.5481 ms; 18 routes measured 1.5988 versus 1.6043 ms. The
  corresponding down projections were also slower. Measured output NMSE was
  at most 1e-13 in that bounded screen. This does not qualify every possible
  checkpoint scale; it rejects the measured implementation, which was not
  installed.
- **Tiny-M native FP4 WMMA.** A direct canonical-FP4-to-BF16 WMMA prototype
  avoided a persistent expanded weight cache but padded a single query across
  the matrix instruction's token dimension. Six-route gate/up regressed from
  0.5056 to 3.8814 ms; 18 routes from 1.4382 to 12.0571 ms. Down projections
  also regressed. Output NMSE was at most 4.2e-10. The matrix instruction alone
  does not compensate for wasted work and packed-weight decoding. This
  prototype was not installed.

These results reinforce the earlier failed compact BF16/hipBLASLt replacements:
small decode batches require attention to packed-weight decoding, launch count
and actual data reuse, rather than assuming a faster arithmetic instruction or
BLAS entry point improves the whole pipeline.

## Evidence and reproduction

All 24 pipeline timing records are checked in as
[`expert-ffn-fusion-2026-10-22.csv`](evidence/expert-ffn-fusion-2026-10-22.csv);
negative native screens are in
[`expert-native-screens-2026-10-22.csv`](evidence/expert-native-screens-2026-10-22.csv).

Machine-local probe sources, original-launcher snapshots and complete logs:
`~/.cache/ds41-runs/matmul-ffn/`. The key files are `whole.cu`,
`baseline-mixed.cuh`, `baseline-batched.cuh`, `whole.log`,
`check-compact-gate-up.log`, `native-scale.cu` / `.log`, and
`native-wmma.cu` / `.log`. They contain synthetic data only.

The maintained correctness fixture can be built with the project's optional
GPU-test configuration and run using the shared GPU lock:

```sh
cmake --build build/server --target ds41-gpu-compact-gate-up -j16
python tools/run_gpu_test.py build/server/ds41-gpu-compact-gate-up
```

The optional GPU-test configuration must already be enabled. These commands do
not load a model. The measurements above used direct standalone HIP builds of
the same production headers, so iteration required seconds rather than model
startup or complete runtime rebuilding. Integrated runtime and end-to-end
validation are recorded separately in the main performance report.

## Native FP4 packed extraction screen

A second screen changes the native FP4 block's local packed representation from
2 × 64-bit words to 4 × 32-bit words. It retains the same 16 input bytes,
E2M1 nibble order, scale multiplication, FP32 accumulation order and BF16
boundaries. The FP2 block representation stays unchanged. This avoids 64-bit
variable shifts in FP4 extraction on gfx1151; it does not expand weights or
change immutable expert pointers.

The isolated screen uses random canonical FP4 payloads, scale code 121, BF16
inputs, official 5,120/2,304 projection widths, six routes/token, and q=2/3/5.
All output BF16 words matched bit for bit. Gate/up improves 1.07–1.09× and down
improves 1.16–1.19×, measured by the median of nine alternating A/B samples,
20 kernel calls/sample. These component results do not establish full-model
throughput. Raw results are in
[`expert-fp4-u32-screen-2026-10-22.csv`](evidence/expert-fp4-u32-screen-2026-10-22.csv).

Other exact alternatives failed the same bounded screen: constructing FP4
values from float bit fields regressed approximately 10–20%; one output row
per warp yielded only 2–4% gate/up improvement and regressed down 5–8%; partial
loop unrolling regressed both projections substantially. These variants were
not installed. Machine-local synthetic probe sources are under
`~/.cache/ds41-runs/ffn17/`: `native-bits.cu`, `native-row1.cu`, `native-u32.cu`,
and `native-unroll4.cu`.

The production-header whole routed projection pipeline A/B then passed bit for
bit in all 24 q=1/2/3/5, resident-format, and route-overlap cases. Baseline and
candidate both include the existing compact gate/up fusion. Native-only
pipeline speedups are 1.04–1.08×, mixed-format cases 1.01–1.08×. Compact-only
controls vary from 0.98–1.00× and execute unchanged kernels. This is a modest
native improvement, not the targeted 1.5–2× component improvement or proof of
17 TPS at 64K. No model was loaded. The same nine alternating samples and ten
pipeline calls/sample as the earlier pipeline fixture were used. Results:
[`expert-fp4-u32-pipeline-2026-10-22.csv`](evidence/expert-fp4-u32-pipeline-2026-10-22.csv).
Machine-local reproduction sources and log: `~/.cache/ds41-runs/ffn17/whole-u32.cu`,
its `baseline-*.cuh`/`.hip` snapshots, and `whole-u32.log`.


## Compact Q2_K down projection reuse

The mixed FFN down projection now computes four output rows per wave, sharing
the four Q8 activation words and scales loaded by each lane. It also computes
each four-byte activation sum once. The minimum correction uses the identical
integer expression `minimum * sum(q8)` instead of packing the minimum into
four bytes and issuing another dot for each output row. Bounded integer
products use full-rate signed 24-bit multiplies on gfx1151; every operand and
result fits signed 24 bits. Per-output FP32 multiplication, accumulation,
warp reduction and final route weighting retain their previous order.
Quantization, expert pointers, version selection and publication are unchanged.

The maintained `ds41-gpu-compact-q2-down` fixture passes 34 cases bit for bit:
q=1/2/3/5, production K=2304/N=5120, independently owned expert matrices,
random Q2 scale bytes and varying finite block scales, extreme signed Q8
values, mixed native/compact format masks, invalid IDs, zero/signed route
weights, null final weights, output padding, smaller K and odd output tails.

A bounded isolated down screen at q3/q5 improved approximately 1.3–1.4×.
The more useful complete routed pipeline A/B passed all 24 cases bit for bit.
Compact-only q3 improved 1.095→1.016 ms with disjoint routes and 1.007→0.909 ms
with complete overlap; q5 improved 1.784→1.636 ms and 1.619→1.459 ms. These
are 1.08–1.11× pipeline gains, not a 1.5× complete FFN improvement. Mixed
resident-format gains are smaller. Native-only controls improve around 1%
from reducing inactive compact dispatch blocks. Sampling, shared/residual
combination and journals remain outside this pipeline probe. No full model
was loaded. Nine alternating A/B event-timed samples, ten pipeline
calls/sample, were used as above. Results are in
[`expert-q2-four-rows-pipeline-2026-10-22.csv`](evidence/expert-q2-four-rows-pipeline-2026-10-22.csv).

Shared IQ2 level-grid, fixed-K unrolling and two-row fused gate/up variants,
adapted from the existing tuned MMVQ implementation, were bit-exact but did
not improve the already fused compact gate/up path. Eight Q2 output rows per
wave regressed markedly; two rows improved less than four. 64/128/256-thread
blocks were close for the four-row Q2 projection; the existing 128-thread
block size is retained.

Machine-local sources/logs: `~/.cache/ds41-runs/ffn17/q2multi*.cu` / `.log`,
`iq2shared.cu` / `.log`, `whole-q2multi.cu` / `.log`, and `check-q2down.log`.
The maintained fixture can be built as `ds41-gpu-compact-q2-down` in the
optional GPU-test configuration and executed through `tools/run_gpu_test.py`.


## Rejected duplicate-expert IQ2 decode reuse

A further prototype paired equal expert IDs across query rows. The leader
loaded each canonical IQ2 gate/up code and decoded its grid/signs once, then
computed two independent Q8 dots. It required no new scratch, sorting,
persistent cache or version/pointer changes. Unpaired rows used the original
arithmetic; all routes kept their own accumulation and SwiGLU result.

The unified kernel passed all 26 current-fused-kernel hidden-output correctness
cases (q1/2/3/5, no/full/partial overlap, odd duplicate counts, native masks,
invalid IDs, independent expert allocations and smaller dimensions), but
regressed disjoint projection timing about 13%. A split dispatch retained a
separate original-arithmetic unpaired kernel and a paired-leader kernel, to
reduce fallback register pressure. It passed all 24 complete routed pipeline
comparisons bit for bit, yet compact disjoint q3/q5 still regressed about
9%/12%. Even the favorable complete-overlap case supplied only 1.015× at q3
and 1.120× at q5. Extra route scans/dispatch and paired kernel resource use
prevented a generally useful improvement. Neither implementation is installed.
Actual model route-overlap frequency was not measured or assumed.

The decisive whole pipeline screen uses the same nine alternating samples,
ten calls/sample and production shapes as the preceding screens. Evidence:
[`expert-iq2-paired-rejected-2026-10-22.csv`](evidence/expert-iq2-paired-rejected-2026-10-22.csv).
Its baseline includes both installed FP4 extraction and four-row Q2 down
improvements. Machine-local sources/logs are
`~/.cache/ds41-runs/ffn17/iq2-pair-prototype.cuh`,
`check_compact_gate_up_pair.cu`, `check-iq2pair.log`, and
`whole-iq2pair.cu` / `.log` with the `paired-*` / `baseline-*` snapshots.

An earlier raw-projection-only screen (`iq2paired.cu` / `.log`) compared
against a historical explicitly spelled XOR-reduction helper and had tiny
NMSE around 1e-14. That screen is not evidence of bit identity. The current
fused-kernel fixture and production-header complete pipeline comparisons above
are the relevant exact checks; the raw discrepancy was not used to justify an
integration. No full model was loaded for these screens.

## One-shot real typed-route diagnostic

`LUCE_DS41_FFN_ROUTE_CAPTURE_DIR` is a private, opt-in diagnostic, with no
normal-serving default or routing-policy effect. After timed requests finish,
create an empty or JSON-provenance `arm` file in that directory and issue an
**untimed** diagnostic request. The first consecutive q2–q5 typed paged
verification forward with prefix snapshots atomically renames `arm` to
`claimed`. Q1 seed forwards, ordinary prefill and normal unarmed requests do
not claim it. Existing `claimed` directories cannot silently overwrite a capture.

Armed state is part of the gathered graph cache key. Only that graph marks
all typed FFN ID/weight matrices as outputs before allocation, preserving the
40 layers' intermediate routing until the whole forward completes. It then
reads each layer's IDs, weights and existing format table on CPU. These
per-layer readbacks are intentionally unsuitable for timed measurements.

Successful completion writes `routes.json`, `histogram.json`, and finally
`metadata.json` (atomic temporary-file renames). Metadata includes q, absolute
positions, slot IDs and optional arm provenance. Raw routes retain zero and
invalid slots for audit; summaries count nonzero valid routes, flag same-token
duplicates, and report experts used by one/two/three/etc. query rows. Compact
format16 receives a Q2_K payload-only perfect-reuse bound, aggregated across
layers; it excludes cache effects, activation operands, classification and
launch overhead, and is not a kernel-speedup prediction. Failures produce
`metadata.json` with `success=false` and do not change inference policy.

The CPU fixture `ds41-ffn-route-capture` checks signed/zero/nonfinite weights,
negative/out-of-range/oversized IDs, within-token duplicates, cross-token
multiplicity, native/compact filtering, disjoint routes, and one-shot file
claim/output behavior. Its standalone CPU run passed. Runtime graph integration
still requires the integrated build and an explicitly armed diagnostic run;
no GPU test or full model was run to develop this capture.
