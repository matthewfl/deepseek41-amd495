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
