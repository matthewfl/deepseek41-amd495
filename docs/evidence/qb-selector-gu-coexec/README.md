# Q_B + four selector-GU coexecution discriminator

Compile-only gate passed. No GPU execution or performance result is claimed.
The artifact is `~/.cache/ds41-runs/qb-selector-gu-coexec-v1`; build session
64070 exited 0. The generator is `bench/prepare_qb_gu_coexec.py`, and its
host timing protocol is `bench/qb_gu_coexec_protocol.inc`.

The private device `.text` and `.note` sections are byte-identical to the
qualified GLOBAL selector-GU v2 artifact used for e9ebd441. The selector
has 253 VGPR, 47 SGPR, 55,296 LDS bytes, 256 threads, wave32, zero private
memory and zero spills. The original canonical reference remains 253/46
VGPR/SGPR with the same LDS and no spills. The function-pointer export is
present in the executable. Both GGML libraries resolve inside this new
artifact; hipBLAS/rocBLAS and their hashes are recorded in compile-gate.json.

This measures **pure BF16 Q_B GEMM**, M=32768, N=2048, K=1280, BF16 output
and F32 accumulation, using the existing attention_dense_overlap.cpp data
formula and hipBLAS operation. These are deterministic synthetic operands,
not captured model activations or weights. It excludes MXFP8-to-BF16 Q_B
weight conversion, activation conversion, and F32 output restoration.
The actual selected rocBLAS kernel cannot be asserted before execution;
the earlier frozen dispatch's resource identity is source-gate evidence,
not proof that this process selects it. There is no full-model or production
wavefront change.

Each packet runs one Q_B and four q128 GU operations on eight experts, with
four distinct activation/output panels and shared fixed expert weights.
Three-arm GU validation retains canonical IQ2, selector IQ2, and independent
CPU-decoded BF16 GPU GEMM references, full F32 and BF16 comparisons, 128 FP64
spots, poison, nonzero/finite and input/metadata immutability checks. Q_B has
64 FP64 spots, full finite/nonzero output, full serial/concurrent output
comparison, poison and immutable weights/input. Validation runs before and
after timing; any failure terminates the run without tolerance changes.

Q_B and GU have dedicated nonblocking streams; a third stream records start
and joined end events. Both modes use the same start barrier, one Q_B,
four serial GU calls, and both completion joins. Only serial mode adds
Q_B-done -> GU-start. Selector launch uses its existing device function
pointer and hipLaunchKernel's explicit GU stream, preserving device code.
Warmup is matched three seconds per mode. ABBA is repeated twice; every
window requires both summed GPU elapsed and wall elapsed >=2 seconds.
Timing uses production-like hidden-BF16-only GU output.

All payloads and numerical references remain allocated through timing.
This standalone probe has no runtime admission provider; library-private
workspace is explicitly unmeasured. It proves neither production owner
admission nor capture/replay. Capture is disabled. A later GPU run needs
parent approval, shared GPU flock, GDB normal-exit proof, a bounded process
tree, and source/binary/library pin verification immediately before launch.

## First authorized run: stopped before timing

Session 52213 terminated with status 1; the GDB inferior exited code 01.
All four-panel GU F32, BF16, independent decoded-weight GEMM, FP64 and
before-timing immutability checks passed. Q_B's initial output was fully
finite/nonzero, and its 64 FP64 spots had maximum absolute error
0.000233139144257. The first **serial** validation packet's GU hidden
output was bit-exact, but Q_B's full BF16 output differed from its initial
gold. The program stopped immediately, before warmup or performance windows.
There is no speed result, automatic retry, tolerance adjustment or profile.
The raw 50ms metrics and timestamped stdout remain in the artifact run-v1.

The mismatch is not yet attributed. In particular, validation poison uses
hipMemset on the default stream before dispatch on nonblocking streams,
without an explicit dependency from poison completion. If that memset is
host-asynchronous, poison and Q_B can race. A bounded diagnostic should
first fix this harness ordering by placing poison on the join stream before
the existing start event, and quantify any remaining discrepancy. This is
a hypothesis, not a demonstrated cause or authorization to rerun.

## Ordered-poison repair and one successful requalification

A separate v2 artifact puts both poison fills on the join stream using
hipMemsetAsync. The existing start event is recorded after both fills on
that same stream, and both worker streams wait on it. Thus poison precedes
all Q_B/GU writes without entering the measured event interval. V1 remains
immutable. Before throwing on any remaining Q_B mismatch, v2 now reports
counts, finite/nonfinite and poison words, first eight differing bit pairs,
finite-pair maxabs/NMSE, input hashes, and saves both full BF16 matrices.
No numerical tolerance changed.

Compile session 58507 exited 0. Device `.text` and `.note` remain identical
to the qualified selector v2. The single authorized GPU session 83126
exited 0, with GDB normal exit. All four-panel F32/BF16, decoded-weight,
FP64, poison, nonzero and pre/post immutability checks passed. All four
serial/concurrent pre/post packets matched the entire Q_B BF16 gold.
This supports the harness-ordering explanation for the first failure,
but the earlier artifact did not save mismatch data, so it is not proof
of its exact cause.

| Joined operation | Mean GPU time |
|---|---:|
| Serial, one Q_B + four GU | 18.06833 ms |
| Concurrent, identical work | 17.76746 ms |

The speedup is **1.01693×**, or **1.665% less elapsed time**, far below the
predeclared 20% pair improvement gate. Both ABBA rounds ran after matched
three-second warmups, and all eight windows exceeded two seconds in both
GPU and wall time. This is a small result subject to normal clock/order
variation; it does not establish a useful production overlap opportunity.
No profile, priority variant, alternate enqueue order or resource partition
was run. Actual rocBLAS dispatch identity and overlap are not inferred from
this unprofiled result. The model-level wavefront redesign remains deferred.

Reproduce the CPU summary with `bench/analyze_qb_gu_coexec.py ARTIFACT/run-v1`.
The run-v2 directory here stores compact logs/receipts; 50ms raw telemetry
and timestamped stdout remain in `~/.cache/ds41-runs/qb-selector-gu-coexec-v2/run-v1`.

## Short execution-overlap profile

One separate host-only profile derivative compiled successfully (session
18472). Both device `.text` and `.note` remain byte-identical to the qualified
selector v2. It links the already installed SDK 7.14 ROCTX library and its
packaged header. Only the warm/timing loops changed: one serial packet and
one concurrent packet, each bracketed by a named ROCTX range. All repaired
pre/post oracles remain. The single authorized SDK kernel+marker+HIP trace
under GDB120 (session 70446) exited 0, all qualification gates passed, and
source/binary/library pins remained unchanged. No ATT or additional variant
was run.

Each named range contains exactly one Q_B kernel on stream2 and four selector
GU kernels on stream1. The actual full Q_B symbol matches the previously
frozen rocBLAS dispatch, as do its SDK-reported VGPR256, SGPR128, LDS51200,
private0, workgroup128 and grid[32768,16,1]. These SDK fields are not the
same as the selector compiler's logical register metadata. Selector trace
resources likewise match the expected fixed operation.

| Single profiled packet | Serial | Concurrent |
|---|---:|---:|
| Q_B execution | 6.36228 ms | 20.86252 ms |
| Four GU execution sum | 13.39872 ms | 15.17808 ms |
| All kernel-duration sum | 19.76100 ms | 36.04060 ms |
| Execution interval union | 19.76100 ms | 20.86252 ms |
| First kernel start to last end | 19.79036 ms | 20.86252 ms |
| Q_B ∩ GU execution intervals | 0 ms | 15.17808 ms |
| Host ROCTX range | 20.30085 ms | 21.00360 ms |

There is **genuine device execution overlap**. In the concurrent packet,
Q_B runs from +0.11136 to +20.97388ms relative to marker start; GU runs from
+0.11868 to +15.30756ms. All five launch API calls have returned by
+0.14600ms. The remaining ~5.666ms after the last GU is Q_B still executing,
not a late host submission or missing launch. The host's event synchronize
begins at +0.15807ms and waits for the joined completion. In serial mode,
the extra Q_B-done -> GU-wait dependency intentionally prevents overlap;
its first GU begins ~18 microseconds after Q_B ends.

Overlap coincides with Q_B taking **3.2791×** as long and the GU sum taking
**1.1328×** as long in this single instrumented comparison. Individual GU
ratios are 0.9590, 1.0527, 1.2447 and 1.3011. This is consistent with shared
GPU-resource interference during overlapping intervals, but interval traces
do not locate the cause in DDR, cache, LDS, matrix issue, or scheduler policy.
They do not show CTA co-residency, WGP residency or global device idle time.
Nor does the trace's single cold packet establish sustained slowdown ratios.

The sustained unprofiled result remains **18.06833 versus 17.76746ms**, not
these profile times. The profile explains why simply removing the event
edge does not hide the two operations effectively: they actually overlap,
but overlapping Q_B duration expands substantially. The pair therefore
does not justify the much larger production wavefront/owner redesign.
Reproduce the offline interval census with
`bench/analyze_qb_gu_coexec_profile.py PROFILE_ARTIFACT/run-v1`.
