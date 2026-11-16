Bounded BF16 library algorithm screen
====================================

Build uses the existing probe command:

    /opt/rocm/bin/hipcc -O2 -std=c++17 --offload-arch=gfx1151 tools/probe_bf16_gemm.cpp -lhipblas -lhipblaslt -o /tmp/ds41-bf16-gemm-all
    /tmp/ds41-bf16-gemm-all --plan --shape output_b --all-algos --budget-ms 18000

GPU execution only in a manager-coordinated window, one shape per child:

    /tmp/ds41-bf16-gemm-all --shape output_b --all-algos --budget-ms 18000 --repeats 3

Shapes remain output_b, q_b, output_a_grouped, with exact BF16 input/output,
F32 accumulation, alpha1/beta0, and no fused epilogue. Workspace remains64MiB.
getAllAlgos enumerates this type/op family; matmulIsAlgoSupported checks the
actual dimensions, strides, batch layout and workspace before a launch.

The coarse phase spends at most55% of the wall-clock budget (starting before
library initialization) launching one timed event per eligible algorithm.
Every eight candidates have before/after default-rocBLAS brackets. Ranking
uses candidate time divided by the mean of its two local brackets. Raw event
samples and brackets are JSONL; coarse results explicitly remain unvalidated.
First-launch library initialization can bias coarse ranking, so an incomplete
scan is not an exhaustive negative result. Summary states enumerated/checked/
supported counts and whether enumeration completed.

At most eight candidates receive local ABBA refinement, up to three measured
repeats per group (plus existing two warmups). Only candidates exceeding1.10x
local default speedup undergo full-output NMSE/nonfinite comparison and the
existing sampled FP64/BF16-rounded golden check. A candidate is promising only
when its `promising_validated` line exists. This screen does not change runtime
selection, qualify full-model quality, or predict complete prefill speedup.
The original heuristic mode and separate full-output conversion test remain
available; all-algorithm mode measures GEMM only.

The deadline stops scheduling further work; it cannot preempt an in-flight
library call or device allocation. Keep an external child timeout around20s.
Per-call initialization and OS scheduling can exceed the advisory budget.
