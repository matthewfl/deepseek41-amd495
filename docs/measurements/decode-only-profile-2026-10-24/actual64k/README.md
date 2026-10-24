# Actual 64K decode-only profile audit

The diagnostic completed with GDB exit 0, clean native shutdown and a verified
clean CPU perf flush. It is explicitly headline-ineligible. Instrumented rates
were 505.0115 cold prefill, 14.4105 cold sustained decode and 15.9401 continued
sustained decode TPS; they do not qualify the normal-performance goal.

Run: `~/.cache/ds41-runs/decode17-b2-cache4-early-decode-profile-v1`, source
`1f77461`. Original settings remain native target/draft, strict ratio 1, exact
indexer, paired B2/qcap3, cache4, early cohort prefetch, unfrozen experts and
replacement/route normalization OFF. Requested/actual blocking flags are 4.
Ready/final native process swap and timed memory swap are zero. Power policy
remains balanced/powersave/balance_performance without changes. All four current
executable/library hashes match original launch provenance.

Actual SDK controls resolve. The fresh 20-sample timestamp probe uniquely matches
CLOCK_MONOTONIC. All 435,938 kernel records lie entirely inside 83 paired selected
regions: 59 cold and 24 continued, exactly the native round counts. Every region
contains kernels (4,605–5,649 per cold round; 4,605–5,633 continued). Warmup has
three native rounds but zero selected regions or kernels; prefill contributes no
kernel trace events. This proves collection coverage by round, not an independent
expected count of every operation.

| Native decode envelope | Wall | Kernel union | Uncovered wall | Kernel union per round |
| --- | ---: | ---: | ---: | ---: |
| Cold, 59 rounds |8.816766 s |7.102062 s |1.714703 s |120.374 ms |
| Continued, 24 rounds |3.956065 s |3.130749 s |0.825316 s |130.448 ms |

Uncovered wall is 29.06/34.39 ms per round, not a measured CPU critical path.
HTTP-case uncovered time includes intentionally untraced prefill and must not be
used for that conclusion. Kernel family names also cannot independently separate
draft versus target roles. Maintained `analyze_kernel_profile.py` produced
`kernel-analysis-independent.json` using the fresh clock probe.

CPU perf records clean flush with expected requested SIGINT exit−2, readable
145,346,100-byte data and no forced kill. Maintained `analyze_spec_cpu_perf.py`
produced `cpu-analysis-independent.json`. Cold native decode contains 4,699
samples: 3,767 SDK-visible, 891 HSA/unresolved/other and 41 application-visible.
Continued has 2,123 samples, including 1,970 without decoded frames, so it cannot
support precise application attribution. SDK-visible includes application calls
through instrumented libraries; it is not equivalent to profiler-worker time.
Inclusive samples overlap and must not be added to GPU durations.

The paused-before-cold-native envelope still contains 25,639 CPU samples across
129.787 s, mainly two HSA stacks; 12,312 contain visible SDK frames and 13,171 are
unresolved/other. The tiny idle smoke therefore did not establish negligible
active-prefill CPU overhead. This record does not identify all those stacks as
SDK pollers or establish a normal-run CPU budget.

All ready/timed/final owner snapshots are invalid and omit the owner object.
Normal publication is configured and experts are unfrozen, but actual publication
counts/hot roster are unavailable in this diagnostic; do not infer zero or invent
totals. This limits comparison against prior normal runs. Original records remain
untouched; adjacent `audit.json` preserves verdicts, coverage, hashes and bounded
analysis. No performance or quality setting is promoted by this profile.


## Component screening priorities

The following durations divide summed kernel time by the actual native round
count. They are diagnostic source-name families, not independent critical paths
or a separation of target and MTP work.

| Kernel family | Cold ms/round | Continued ms/round |
| --- | ---: | ---: |
| Dense/other linear | 44.631 | 46.312 |
| Expert FFN | 36.324 | 41.434 |
| Attention | 7.713 | 7.850 |
| Routing/indexing | 6.953 | 7.643 |
| Copies/fills | 5.263 | 5.861 |
| Elementwise | 4.697 | 5.025 |
| Quantization | 0.558 | 0.647 |
| Unclassified kernels | 14.235 | 15.676 |

The native MXFP8 matrix-vector kernels alone account for 39.481/40.959 ms per
round. This supports screening the maintained BF16-weight/F32-activation vector
path on the smaller matrices, with persistent decoded weights and realistic
cache interference. It does not justify replacing every matrix: BF16 shadows
increase packed weight traffic by approximately 1.94 times, and the large
matrices already stream close to available bandwidth. Prior BF16 WMMA screens
rounded activations and are a different experiment. Any candidate needs both
numerical validation and a bandwidth-aware small test before integration.

The production Engram prefix/wait/suffix experiment remains separately isolated
until its actual transaction rollback and suffix replay fixture passes. It aims
to overlap exposed I/O with existing GPU work; it cannot eliminate the roughly
40 ms of dense work or 36–41 ms of expert work in this diagnostic. Earlier normal
runs had only 1.60/2.96 ms exposed Engram wait per round, so a successful overlap
is not by itself evidence of a large throughput increase.

At the observed diagnostic yields, 17 TPS would permit 126.620 ms per cold round
and 154.412 ms per continued round, versus measured 149.437/164.836 ms. Those
22.817/10.424 ms differences include instrumentation effects and cannot be used
as the required savings for normal serving. The authoritative uninstrumented
same-profile gate remains the campaign table; neither this trace nor best rates
from different profiles proves the goal.


## Unclassified-kernel source audit

The former 14.235/15.676 ms unknown family is mainly a naming-classifier gap,
not newly discovered dispensable work. Adjacent `unknown-classification.json`
preserves the exact names and conservative source groups; it does not split
mixed target/draft roles.

| Named work | Cold ms/round | Continued ms/round | Source/contract |
| --- | ---: | ---: | --- |
| Binary vocabulary scan / BF16 rerank | 2.335 / 0.555 | 2.533 / 0.613 | `ggml-cuda/ds41-vocab.cu:34,76`: existing scan and exact shortlisted-weight dot products; not a new conversion. |
| Paged sampling and prefix journal | 1.539 | 1.660 | `ggml-cuda/ds41-sample-capture.cuh:38,98`: counts, cadence-selected sample, per-prefix counts/sample images for rollback. |
| Native FP4 routed down / gate-up | 1.164 / 0.344 | 1.351 / 0.383 | `ggml-cuda/ds41-mixed-kernels/src/hip/routed_gemv.hip:53`: actual native matrix products, retaining BF16 boundaries and route weights. |
| HC pre / post / collapse | 1.073 / 0.514 / 0.318 | 1.137 / 0.568 / 0.325 | `ggml-cuda/ds4-hc.cu`: trained hyperconnection operations. |
| Broadcast repeat / concat / range | 0.731 / 0.976 / 0.372 | 0.864 / 1.155 / 0.407 | `binbcast.cu`, `concat.cu`, `arange.cu`: materialized graph assembly, not a precision conversion. |
| Mixed FFN prepare / initialize / expand / combine | 0.488 / 0.245 / 0.223 / 0.618 | 0.513 / 0.261 / 0.240 / 0.634 | `ds41-adaptive-ffn.cu:54–81` and native mixed-FFN helpers; route input/output layout and ordered shared combine. |

Paths above are relative to `runtime/deps/llama.cpp/ggml/src/`. Remaining names
include row gather/scatter, vendor GEMM, elementwise operations and draft QAT.
No large hidden dequantization or repeated full-weight packing appears in this
family. The vocabulary scan is already the qualified binary candidate path;
changing its numerical/scoring or shortlist policy is not a lossless removal.

One concrete structural possibility is reusing identical combined mapped
attention masks within a round. `deepseek4_graph.cpp:4106–4142` independently
constructs padded lane masks with repeats and concatenations. A future cache
would need exact source-mask identities, row geometry, padding and causal layout
as its key, with no cross-round reuse or stale input ownership. However, **all**
repeat+concat+range kernels together cost only 2.080/2.426 ms per round, and many
have unrelated consumers. That upper ceiling does not justify implementing this
as the next major optimization.

Similarly, moving `ds41_capture_rows` into block zero of the existing batched
route-sum kernel could remove a launch, but it must retain ordered counts,
sampling cadence and every rollback prefix image. It does not eliminate the
capture's underlying work and its plausible ceiling is below the separate
0.618/0.634 ms combine cost. No implementation is proposed. Disabling sampling,
removing prefix images, dropping native work or skipping trained HC operations
would violate the maintained contracts rather than establish a valid saving.

The source audit therefore rejects the unknown family as a hidden large-copy
lever. The dominant measured matrices and separately tested prefix/capture
reuse remain more substantial targets; no additional GPU experiment was run.
