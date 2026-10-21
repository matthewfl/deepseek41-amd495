# Bounded q1 attention precision diagnostic

This diagnostic isolates the existing D=512 attention implementations. It does
not change production dispatch or precision policy. Inputs are random projected
queries, a 128-row raw ring, F16 compressed history, a sorted logical selection
of 512 rows, per-head sinks and nontrivial masks. Forward query RoPE and inverse
output RoPE remain enabled. Compact staging uses real get-rows/cast/concat graph
operators; no selected-row or raw-ring work is hidden in a CPU preprocessing step.

Eight cases cover two seeds, 32K/64K history and an actual F32-to-F16 appended
compressed row. Every compact F32 result is bit-identical to the original F32
full-history scalar result. Compact F16 scalar is bit-identical to the existing
F16 segmented scalar path; both round the current raw ring to F16. The WMMA
candidate additionally rounds Q and softmax probabilities to F16 while retaining
F32 accumulation and output. Its approximation is reported, not treated as
whole-model quality approval.

## Measured ranges

HIP-event times below are ten-iteration ranges across the eight cases. Staging
and attention are timed separately and exclude projection, FFN and full model
execution. A local backend overlay relaxes only the existing WMMA q1/640-row
eligibility guards; no such backend change is committed or enabled by default.

| Path | Attention ms | Staging ms | Numerical screen versus original F32 |
| --- | ---: | ---: | --- |
| Full-history F32 scalar | 1.744–2.092 | 0.159–0.563 | Reference |
| Dense F16 segmented scalar | 1.675–2.018 | 0.009–0.014 | NMSE <=8.27e-9 |
| Selected-640 F16 scalar | 1.627–1.949 | 0.030–0.043 | Exact dense F16 result |
| Selected-640 F32 scalar | 1.666–1.986 | 0.025–0.038 | Bit-identical reference |
| Selected-640 F16 WMMA requested | 0.235–0.318 | 0.028–0.046 | NMSE <=3.92e-8 |

Maximum WMMA error is 1.195e-5, at most 0.0322% of the corresponding reference
peak in these inputs. This does not establish model-level error over 40 layers.
Compaction alone gives a modest scalar improvement; the large attention speedup
requires the matrix implementation and its explicit rounding boundary. F16
segmentation alone is not a large win. Full-model integration remains pending.

The existing `mla_stream_topk_launch_count` does not count the WMMA branch: that
branch returns before its increment. Zero from this counter cannot prove that
WMMA was skipped. A separate GDB HIP-launch interception confirms the exact
`ds4_flash_attn_d512_streaming_wmma_kernel<1, false, true, 16>` entry in the local
overlay. Its final eight-case run also passes the strengthened scalar-equality
assertions; inferior 1022689 exits normally.

## Reproduction and evidence

`ds41-gpu-q1-attention-precision` is a diagnostic fixture. An ordinary backend
retains its normal q1 eligibility guards; the `WMMA_requested` label records a
request, not proof that the backend selected it. Do not infer the table above
from running the normal backend without the local diagnostic overlay.

The measured executable was compiled from this repository's test source and
linked against unchanged native libraries, using only
`LD_LIBRARY_PATH=/tmp/ds41-wmma-q1` for the isolated HIP-library overlay. GPU use
was serialized with `~/.cache/ds41-gpu.lock`; GDB inferior 1022454 exited normally.
Evidence is under `~/.cache/ds41-runs/q1-attention-precision/`:
`matrix-gdb.log`, `results.json` and `dispatch-gdb.log`. Raw first probes are
`/tmp/ds41-q1-attention-precision{,-v2}.log`.
