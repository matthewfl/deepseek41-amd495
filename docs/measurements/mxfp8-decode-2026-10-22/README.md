# Five-column MXFP8 projection experiment

These are component measurements, not new end-to-end TPS numbers. All GPU work
used `/home/llm-server/.cache/ds41-gpu.lock` and no model was loaded in full.
The single selected official prepared tensor was read by
`ds41-dense-precision-probe`; default precision, F32 activations/output and exact
native E4M3/E8M0 weight decoding remain unchanged.

A standalone synthetic launch/unroll sweep first compared 2/4/8/16 rows per block
and one/two/four weight-block loop unrolling, for 1–8 activation columns at model
shapes. Four-row/two-block remains the best or close to best for the dominant
2/3-column query expansion. Query B moves 43.25 MB per call in about 0.191 ms:
roughly 226 GB/s, already close to the machine's nominal 256 GB/s bandwidth.
A twofold speedup of that isolated operation needs fewer bytes or more reuse;
launch tuning alone cannot provide it.

Five-column large projections behave differently: one-block scheduling and two
rows/block reduce instruction/register pressure without changing each column's
FMA or reduction order. `official-ab.jsonl` contains two alternating baseline /
modified runs, each with two warmups and 20 measured graph executions. Modified
code was compiled separately and its exported dispatch function interposed with
`LD_PRELOAD`, keeping the remaining production backend identical.

| Official tensor | Shape input→output | Baseline ms | Modified ms | Speedup |
| --- | --- | ---: | ---: | ---: |
| Query B | 1280→32768 | 0.3263 | 0.2206 | 1.48× |
| Output B | 8192→5120 | 0.3459 | 0.2482 | 1.39× |
| Grouped output A | 8×(4096→1024) | 0.2839 | 0.1539 | 1.84× |

The initial sweep also changed small shared-FFN schedules. Those changes are
**not included**: shared-down regressed slightly and these paths are a smaller
opportunity. The final code keeps the original four-row/two-block specialization
for small five-column matrices. Widths 1/2/3/4/6/7/8 are unchanged.

`correctness.log` records the real GGML output fixture with widths
1/2/3/4/5/8/9/33/513, odd output rows, grouped/gapped activations, explicit F32
and default precision, output guards, constrained workspace, and two additional
large odd-row five-column cases which exercise the new launch. An independent
decoded F64 oracle is used. Narrow output NMSE is about 4e-15; the changed
specialization has no BF16 rounding boundary or new persistent allocation.

The checked-in raw A/B data precedes the final restriction that restores small
five-column FFNs to the original specialization; only the three large rows
above are claims for the final change. Full-model throughput impact remains to
be measured after integration. The trace's dominant target verification width
is three; the five-column gains apply to the smaller draft workload, so they
must not be extrapolated to a 1.4–1.8× server speedup.

## Longer paired execution and vendor-library audit

The follow-up `official-ab-300.jsonl` uses 300 measured graph executions per
format, alternating baseline/modified twice on the same official tensors. The
probe's explicit repeat bound is raised to 2,000 to support these subsecond
small-matrix timing loops. Width and other allocation bounds are unchanged.

| Five-column native operation | Baseline wall ms | Modified wall ms | Speedup |
| --- | ---: | ---: | ---: |
| Query B | 0.4060 | 0.3069 | 1.32× |
| Output B | 0.4119 | 0.3318 | 1.24× |
| Grouped output A | 0.3389 | 0.2461 | 1.38× |

These wall times include graph dispatch and synchronization. The longer cohort
has higher overhead than the earlier short cohort, so use the conservative
1.24–1.38× component range when discussing an expected benefit. Both cohorts
show about 0.08–0.10 ms saved per large five-column projection. No full-model
throughput improvement is established by either table. A single other agent's
compiler was active during this follow-up; there was no large CPU build or
concurrent GPU execution. The kernel launch guard is limited to exact gfx1151.

For prefill, `bench/vendor_dense_probe.cpp` tests existing rocBLAS solutions
rather than introducing another GEMM kernel. It enumerates matching solutions
through the installed rocBLAS beta API, benchmarks BF16 input and output with
F32 accumulation, and compares sampled results with an independently computed
dot product rounded to BF16. The optional explicit algorithm index is specific
to an installed vendor-library version; this is a diagnostic, not an engine
policy or a portable algorithm identifier.

For Query B at 4,096 tokens, an initial result appeared to improve 35.96 ms to
14.19 ms. This **did not survive a warm alternating comparison**: once the
large concurrent CPU build ended, default versus candidate times were
14.84/14.55, 14.15/13.89 and 14.53/14.72 ms. Therefore no algorithm-selection
patch is justified. The false initial improvement is retained here as evidence
that warmup and CPU/package contention matter on shared-memory hardware.

A physical BF16 weight transpose was also tested as a way to use NN instead of
current TN GEMM without increasing the eventual temporary weight buffer size.
Default NN took 18.27–20.24 ms versus TN 13.59–15.12 ms. Enumerating all 64 NN
solutions produced a best sampled time of 15.23 ms, also slower than current
TN. The numerical samples matched the independent BF16 oracle exactly. This
layout change was rejected, and no persistent decoded weight cache or
inference-time autotuning was added.

Reproduce the optional vendor diagnostic with the installed ROCm headers and
libraries (only while the model server is stopped):

```sh
/opt/rocm/bin/hipcc -O3 --offload-arch=gfx1151 \
  bench/vendor_dense_probe.cpp -lrocblas -o /tmp/ds41-vendor-dense-probe
flock ~/.cache/ds41-gpu.lock /tmp/ds41-vendor-dense-probe \
  32768 4096 1280 -1162086097
flock ~/.cache/ds41-gpu.lock env DS41_ROCBLAS_NN=1 \
  /tmp/ds41-vendor-dense-probe 32768 4096 1280 -1
```

Omitting the final argument enumerates all supported solutions. This is an
explicit small synthetic diagnostic and is not a CTest or production startup
step. The NN scan log used one warmup/two measured calls per candidate to bound
exploration; alternating confirmation runs use four warmups/ten measured calls.
