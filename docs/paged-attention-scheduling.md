# Paged attention scheduling screen

`DS41_ATTENTION_SCHEDULING_SWEEP=1` selects an opt-in mode of the existing
`ds41-gpu-paged-attention-batch` fixture. Its normal maintained case is unchanged.
The screen varies existing `GGML_CUDA_MLA_STREAM_WMMA_HEAD_GROUPS=1/2/4` with
`GGML_CUDA_MLA_STREAM_WMMA_WAVES=16`, without changing kernels or dispatch policy.

All three configurations use the same F16 Q/K/V and softmax weights, F32
accumulation/output, selected-row order and per-head reduction association.
Head groups schedule independent heads within a block. All 72 configurations
across 24 geometries pass bit-identical output comparison to groups2/waves16.
Each configuration also passes masked-future compressed-row poisoning and
future-current-raw-row isolation checks. Geometry covers q2/q3, 64K context,
ratios1/2, selection overlap0/50/100%, fragmented physical pages, sinks, query
and output RoPE, 512 selected rows and low/high query scales.

Each timing record measures ten warm graph executions; three samples are
printed per configuration, for 216 records. Group order reverses for the high
scale seed. The graph includes raw union staging and attention. Stream-event
elapsed time includes submission gaps; `graph_wall_ms` separately includes CPU
submission and final completion wait. These are not summed isolated kernel
durations, cold-cache timings or complete model performance.

| Query rows | Groups1 median event ms | Groups2 median event ms | Groups4 median event ms |
| --- | ---: | ---: | ---: |
| 2 | 0.2783 | 0.3368 | 0.4977 |
| 3 | 0.2782 | 0.3357 | 0.4981 |

Paired geometry medians give groups1 a 1.182–1.236x speedup over groups2. This
supports a same-prefix whole-model A/B; it does not establish a decode TPS gain.
No production default is changed. The global head-group option also affects
eligible indexed contiguous prefill streaming WMMA, so changing it for a full
run can alter prefill scheduling. It does not affect the separate dense
high-ratio attention or ordinary D256 draft attention.

The existing waves8 kernel retains the same storage precision but changes dot
association: four slices per wave followed by an eight-wave score reduction,
instead of two slices per wave and a sixteen-wave reduction. It is excluded
from this exact scheduling screen and requires separate numerical evidence.

Reproduce after building matching native libraries:

```sh
DS41_ATTENTION_SCHEDULING_SWEEP=1 python3 tools/run_gpu_test.py build/server/ds41-gpu-paged-attention-batch
```

The measured overlay links the existing native libraries read-only. Machine-local
evidence: `~/.cache/ds41-worktrees/verify17/build/overlay/attention-sweep-final.log`,
`attention-results-final.json`, and `build-attention.log`. GPU work was serialized
with `~/.cache/ds41-gpu.lock`; the fixture exited normally.

## Separate waves8 diagnostic

Set both `DS41_ATTENTION_SCHEDULING_SWEEP=1` and
`DS41_ATTENTION_WAVES8_SWEEP=1` for the separate existing-kernel diagnostic.
It reports finite numerical differences against groups2/waves16, without
asserting quality approval or bitwise parity. Future compressed/raw isolation
still requires exact equality within the selected configuration.

The 24-geometry screen passed isolation but rejected waves8 for performance:
median q3 graph-event time was 0.4283 ms at groups1, 0.5094 ms at groups2 and
0.7660 ms at groups4, versus 0.2782/0.3357/0.4981 ms for waves16. Worst observed
NMSE was 9.254e-11 and maximum absolute difference 3.286e-5. These are local
operator errors, not a whole-model quality result. Evidence is beside the
waves16 artifacts as `attention-waves8.log`, `attention-waves8-results.json` and
`build-attention-waves8.log`. No production setting changes.


The optional `GGML_CUDA_MLA_PAGED_WMMA_HEAD_GROUPS` selector scopes an existing
1/2/4-head-group scheduling choice to the mapped paged WMMA path. Unset or
invalid values fall back to `GGML_CUDA_MLA_STREAM_WMMA_HEAD_GROUPS`.
Contiguous prefill ignores the scoped selector. No new profile default is
installed, and wave count/precision remain unchanged.

The maintained fixture explicitly overrides ambient production head-group
settings. Its default remains paged/global HEAD2; setting
`DS41_ATTENTION_PAGED_HEAD_GROUPS=1` or `=4` runs all 144 geometry/numerical
cases with that paged candidate against the HEAD2 serial-q1 oracle, preserving
the existing cropped tolerance and full future-isolation checks. Scheduling
sweeps now vary the scoped paged setting over q2/q3/q4/q5 and ratios1/2/4 while
the contiguous/global setting stays HEAD2. This prevents an inherited scoped
override from silently masking the requested sweep. These selector/fixture
changes require integrated GPU validation before any default or throughput
claim is updated.
