# Arena warmup failure: unused shared-FFN Q8 producer

Independent source audit only: no build, GPU run, NVMe reads or production
changes were performed. Actual failure artifact:
`~/.cache/ds41-runs/decode17-normal-arena-scoped-split5-draft1024-q4/gdb.log`.

The first one-token graph has4054nodes, planned transient4096bytes,
retained0, admitted backing467173376bytes. Its first allocation fails:

```text
request=2880 lifetime=retained T=4096 M=0 t_bump=0 m_bump=0 owners=0
```

The graph dump identifies the first shared FFN sequence:

- node81/82: gate/up `MUL_MAT`, output F32[2304,1].
- node83: `GLU`, output F32[2304,1].
- node84: down `MUL_MAT`, output F32[5120,1].

The GLU fusion dispatch calls `ggml_cuda_q8_memo_for_producer`. This generic
helper accepts any quantized following matrix, allocates retained Q8_1 output,
and chooses the activation-plus-Q8 producer kernel. For2304activation columns,
512-element padding produces2560columns. Q8_1 uses36bytes per32 values:
`2560/32*36=2880`, matching the first failing request exactly.

The actual shared down matrix is native MXFP8. `ggml_cuda_mul_mat` explicitly
dispatches MXFP8 before generic MMVQ: supported small-column native GEMV reads
F32 activations directly and never consults the Q8 memo. Its producer-derived
pool sizing correctly assigns no retained activation bytes. Generic MMVQ
eligibility explicitly rejects MXFP8, but the generic producer helper does not
apply that consumer-dispatch test. The arena exposes this existing redundant
allocation/work; increasing its retained budget would conceal the mismatch.

The safe correction is to create producer Q8 only when the actual following
consumer can use that memo. Existing `ggml_cuda_mul_mat_takes_mmvq` provides a
more precise dense-consumer predicate than `ggml_is_quantized`; routed
`MUL_MAT_ID` needs its own separately correct predicate. Preserve real MMVQ
memo reuse rather than disabling all producer fusion. Both GLU producer
variants write their F32 activation through the same
`ggml_cuda_op_swiglu_ds4_single`; removing the unused auxiliary output should
not change native MXFP8 inputs, but actual model-free bit comparison is still
required before integration.

The minimal numerical regression graph is separate F32 gate/up[2304,1],
SWIGLU_DS4, then native MXFP8 down[2304,5120], memo enabled. Its qualified arena
retained bound should remain0. Demonstrate old code fails under that bound,
new code succeeds, native outputs match memo-off/default execution exactly,
and a genuine legacy MMVQ graph still retains/reuses Q8 correctly. The arena
agent owns that reproducer/fix; this audit does not claim a passing GPU test.

A related generic-helper issue is plausible for larger ordinary quantized
matrices that dispatch MMQ or a decoded BF16 shadow rather than MMVQ. The
helper presently checks neither actual dense dispatch nor width selection,
while MMQ quantizes its own activation layout. This is an **unverified broader
case**, not evidence of another observed failure. No such workload or sizing
bound was changed in this audit; use a dispatch-matched fixture before drawing
further conclusions.
