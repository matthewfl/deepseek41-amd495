# Q_B output delivery: profile-driven improvement, still below the integration gate

The new coalesced BF16-output control improves the original external adapter
**1.3556x**, retaining F32 accumulation and exact BF16 boundary values. Against
the fastest vendor path in the same run it is only**1.0369x**, with one rotated
window regressing. It **fails the1.20x integration gate**. No production change
or new server benchmark follows; the qualified untraced baseline remains569.632TPS.

## Profile the actual slow kernel first

One unchanged kernel image from the previous fixed Q_B test is reused. A new
host-only numerical fixture omits warmup/timing but retains its original full
finite/FP64/guard/immutable gates. Before the first external dispatch, a bounded
file acknowledgement lets the parent verify the child's actual coherent7.14
HIP/HSA/rocBLAS/Lt mappings. This diagnostic gate is outside the kernel and is
not a serving implementation or timing measurement.

GDB/capture/decoder exit normally in6.14s. Dispatch82 is the sole matching
external kernel, WG256/grid5632CTAs. The captured code object SHA exactly matches
the unbundled original `kernel.o` image. All576observed CU1/SIMD0 waves start at
the actual symbol, end at `s_endpgm`, remain in the correct function/object and
have480WMMA plus40barriers. There are no excluded waves or overflow/cutoff
warnings. The12.29MB raw trace fits its64MiB capacity. All wave timelines and
decoded instruction timestamp checks close.

| Selected-wave observation | Value |
| --- | ---: |
| LDS loads / WMMA |2.33333|
| Retained qualified rocBLAS comparison LDS loads / WMMA |1.00000|
| Mean first-to-last WMMA interval |125276.87raw ticks|
| Mean last-WMMA-to-end interval |49852.68raw ticks|
| Mean first-global-store-to-end interval |49038.55raw ticks|
| Mean complete wave lifetime |182289.58raw ticks|

About27.35% of summed recorded wave lifetime follows the final matrix instruction,
mostly after stores begin. This is **not**27.35% removable kernel wall time.
Waves overlap and have different scheduling/latency histories. The retained
rocBLAS capture uses another runtime/context and its restricted202complete-wave
population; no paired wave-latency ratio is claimed. Peak8recorded waves is not
an achieved global occupancy measurement.

The largest summed core wait is `vmcnt(0)` before next LDS publication; its
median individual stall is zero. LDS-fragment waits are also present. Summed
stall fields are overlapping accounting, not exclusive memory-service times.
No DDR saturation or free-compute overlap is inferred. The concrete output
mechanism is visible in source/ISA: the single-buffer path stores F32 fragments
directly to global with a large column stride, followed by a separate BF16
conversion in the adapter.

## Same-shape constant-dimension check

A wrapper-only compile puts M32768,N2048,K1280 literals inside the kernel while
keeping the original tile/layout/math. Compilation takes less than a second;
private/spills remain zero and VGPR120/LDS32256 are unchanged. Static entries
fall1516→1401(7.59%), SGPR31→28. All48static WMMA and48scalar global stores remain.
This is a compile-only simplification, not executed instruction or cycle savings.
It is deferred without GPU timing and must not be called a rejected numerical
implementation or added to the measured output-control speedup.

## Structured output change and isolation controls

The private copy of the MIT upstream header adds two defaulted worker-template
parameters: `Output=T` and `CoalescedOutput=false`. Existing instantiations keep
the original behavior. Accumulator fragments and matrix instructions remain
F32/BF16. Only the C storage path changes when explicitly instantiated.

The existing chunked C epilogue can reuse the single LDS allocation after matrix
operands retire. A130-F32 pitch and48columns occupy24960bytes, within the existing
32256bytes; two groups cover96columns. The F32 control uses the original coalesced
store helper. The BF16-output specialization converts four F32 values with the
original unsigned BF16 RNE expression and emits coalesced packed stores. Output
bounds and an individual-element fallback are retained. This adds four source-
level epilogue barriers; their dynamic candidate count is not separately traced.

| Compile resource | Original | Coalesced F32 | Coalesced BF16 |
| --- | ---: | ---: | ---: |
| Logical VGPR |120|121|180|
| SGPR |31|31|33|
| LDS bytes |32256|32256|32256|
| Private/spills |0|0|0|

The BF16 epilogue's register increase remains a real cost. Compiler occupancy
comments are not used as achieved occupancy evidence. No extra global workspace
is introduced by coalescing. In a production implementation the typed output
would remove the268,435,456-byte F32 temporary; this fixture retains that owner
identically across all arms, but the BF16-output kernel never receives or reads
it. A guarded BF16 output adds512diagnostic bytes equally for all arms.

The patch is confined to the worker template/output helper and a wrapper.
[Upstream MIT source](https://github.com/adelj88/rocm_wmma_gemm/tree/ea3aa74fc984b9d1ef7c48b86cdcc45c93b732b2)
remains pinned; its license and the project's existing NOTICE are retained.
The private header diff is included for review. There is no serving flag,
model precision policy, router or tensor graph change.

## Five-arm complete-cost result

| Arm | Raw kernel ms | Complete adapter ms |
| --- | ---: | ---: |
| rocBLAS BF16 output |6.82350|9.16730|
| Preselected Lt1078 BF16 output |6.94946|9.02623|
| Original external F32 output + conversion |8.27470|11.80033|
| Coalesced F32 output + conversion |7.16086|10.50130|
| Coalesced BF16 output, F32 accumulation |6.68395|8.70465|

All arms charge original MXFP8 weight decoding, F32→BF16 activation conversion
and final BF16→F32 graph-result promotion. The last arm alone omits the now-
internal F32→BF16 result pass. Its raw-kernel time **already includes BF16 output
rounding**, unlike the F32-output arms; complete adapter cost is the primary
fair comparison. No lower-precision accumulator is used.

Before and after timing, all67,108,864 output words in both new arms match the
unchanged original external adapter **bit for bit at the promoted BF16 boundary**.
The code explicitly throws on any difference; equal error summaries alone are
not being substituted for equality. Both also pass the original full finite/NMSE,
64independent FP64 spots, original/converted input immutability and F32/BF16 output
guards. Full error versus rocBLAS is5.18518e-10NMSE; FP64 error including BF16
rounding is2.92703e-6, below the unchanged1e-5 gate. These are synthetic operator
inputs, not full-model language-quality evidence.

Thirty-second five-arm warmup precedes three raw and six complete rotating
windows per arm. Windows target600ms via estimated repeats; actual event totals
are retained without claiming a guaranteed minimum. GDB exits normally with
actual coherent library mappings, unchanged binary hash and shared GPU lock.
Power mode remains unchanged. Firmware clock/power samples are filtered and
not used as an exact active-cycle normalization.

Coalescing alone improves the external complete adapter1.1237x. Coalesced BF16
output improves it1.3556x, but comparison with the same-run faster vendor path
is1.0369x. One of six paired vendor/BF16 windows favors the vendor, so neither
large nor uniformly directed integration benefit is established. No full-model
run or additional geometry search follows this result.

## Transferable lessons and next decision

A smaller register count is not proof of a better operand schedule: the original
external kernel does more LDS instruction work per matrix instruction than the
retained vendor kernel. Output delivery is also a real part of GEMM. Separating
accumulator and output types removes a transport roundtrip without changing the
activation or accumulator precision, and the same-process ablations demonstrate
that mechanism rather than inferring speed from a tail percentage.

This provides a correct, near-vendor open-kernel research option, **not a measured
large improvement over the current engine**. Keep production unchanged and do
not count its35.6% improvement over its own slower baseline toward server TPS.
The1000TPS goal remains unmet. Approximate expert work reduction remains outside
this experiment while the user's scope question is unanswered.

Reproduce with the maintained `capture_external_wmma_qb_att.py` and
`analyze_external_wmma_qb_att.py`; `prepare_external_qb_fixed_shape.py` is compile-
only. The output controls use `prepare_external_qb_coalesced_output.py`,
`prepare_external_qb_output_host.py` and `analyze_external_qb_outputs.py`.
All GPU execution requires the shared lock. Raw artifacts are under
`~/.cache/ds41-runs/external-wmma-qb-att-v1/`, `external-qb-fixed-shape-v1/`,
`external-qb-coalesced-output-v1/` and `external-qb-coalesced-host-v1/`.
