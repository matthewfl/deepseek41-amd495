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
