# Remaining Other GPU work after the 464.515 TPS run

This is an offline audit of the finalized `four128k-fused64-marker-profile-v1` trace, not a new benchmark. The fresh four-stream scope is524,288 tokens,1128.678228133s,464.515029TPS. The1000TPS target is524.288s:604.390s remains. `analyze.py` uses the frozen parent's ordered family classifier and timestamps, and counts every kernel name in Other GPU (not merely the top45). `receipt.json` records all names/counts/durations and the source analysis hash. Exact family-sum closure is within3e-14s.

| Family | Calls | Active kernel seconds |
|---|---:|---:|
| Conversion |236,138|64.122226|
| Hyperconnections |42,744|39.636138|
| Copy/fill |1,537,527|30.381579|
| Normalization |35,413|27.836814|
| Selection |6,814|15.198809|
| RoPE (excluding attention post pass) |18,936|3.785195|
| Other unclassified |55,350|4.681940|
| **Total** |**1,932,922**|**185.642700**|

These are accumulated kernel durations, not independently removable critical-path fractions. Some families overlap at microsecond scale; the trace's global GPU interval union1035.976857s and outside-GPU92.701371s remain separate. Erasing all185.643s would still leave943.036s (556TPS) under the optimistic subtraction model; Other alone cannot close604s.

## Largest exact operations

| Operation | Calls | Seconds |
|---|---:|---:|
| RMS1024, unweighted |11,282|19.833898|
| MXFP8→BF16 weight decode |68,111|17.777568|
| HCpost vec4 |10,440|16.966150|
| runtime copyBuffer |801,258|15.741609|
| BF16→F32 vector conversion |76,147|15.151153|
| Strided F32→BF16 conversion |40,352|14.036398|
| Contiguous F32→BF16 conversion |36,591|13.273228|
| Scalar-layout F32 copy |16,977|12.068045|
| HC collapse |10,768|10.501384|
| HCpre mix |10,688|9.606589|
| top-k radix tiles |780|8.443533|
| RMS1024, weighted |16,543|7.749333|
| indexed selected-row preprocessing |4,704|3.850144|
| HCpre split |10,688|2.559380|
| contiguous F32→F16 copy |705,788|1.204535|

**There is no measured fill storm:** runtime fillBufferAligned is only284calls/0.011155s. The huge count is copies and casts, not per-expert zeroing. Descriptor/route builders belong to the separately reported expert-preparation/combine family; their timings must not be reassigned here. Journal capture contributes only0.458538s within unclassified, and journal validation0.056697s. These are poor first targets for the remaining gap.

## Source-grounded opportunities and constraints

**Batched canonical raw-ring publication is the clearest launch-count architecture boundary.** In [deepseek4_graph.cpp](../../../runtime/src/deepseek4/deepseek4_graph.cpp#L2870), prior chronological raw rows are snapshotted before ring mutation. The wide-batch fallback at lines2915–2927 then loops over its final128 rows, constructing a separate F32→F16 CAST and CPY into each ring slot. The whole current batch is already consumed directly by attention; only the final tail must persist. This is structurally consistent with the observed705,788 tiny contiguous F32→F16 kernels and801,258 runtime copy kernels, but names alone do **not** prove every one belongs to this loop. A128-row loop can contribute256 dispatches per band/layer; the global count must not be treated as an exact endpoint count.

A bounded batched cast-and-ring-scatter publication could write each physical slot once, using existing final-tail source, absolute position modulo128, F16 RNE and original slot strides. It needs no new persistent owner and must run only after prior-window snapshot reads complete, before any next-band consumer/publication. The other graph.cpp compressor state/cache CPYs (e.g.1540–1552,1930–1944) have distinct chronological/pooling dependencies and must not be folded into a generic unordered copy list. Partial chunks, final short bands, cancellation, graph replay and canonical ring equality must remain exact. Existing `raw_write_rows`/`ggml_set_rows` branch around2897–2908 is an existing bulk-publication mechanism worth checking before inventing another operator. This is not another output-A pack optimization.

The *optimistic* GPU subtraction ceiling for the two named tiny-kernel classes is16.946144s, and only an unknown subset is ring publication. The materially larger possibility is fewer host node/launch operations and graph construction costs: roughly1.5million dispatches are involved. The outside-GPU92.701s is an absolute scope ceiling, **not** evidence those launches caused it or that this boundary can remove it. No API-duration trace was collected in this marker-only full run. Before implementation, attribute representative CAST→CPY sequences to the prepare marker and canonical raw-ring source, then use a bounded HIPAPI/CPU profile to test whether launch/setup dominates the corresponding gaps. Previous output-A CPU evidence must not be reused as proof for this new boundary. Savings cannot be added to both copy GPU time and already-overlapped CPU intervals.

**HC same-call fusion is the largest already-grounded multi-pass tensor boundary.** HC alone is39.636s, and total normalization27.837s; their combined67.473s is only an intentionally loose upper bound because many RMS nodes are unrelated and the real fusion still performs arithmetic and output writes. Actual post16.966s→collapse10.501s→RMS subset is a source-supported sequence in `ds4_define_prefill_hc_pre`/the attention post branch. Existing same-call work targets this exact sequence and retains the F32 coefficient GEMM and split; no duplicate kernel is proposed here. **The subsequent [actual-stager qualification](../hc-same-call-stager/README.md) failed its accumulated numerical gates, and the [ISA audit](../hc-norm-isa-audit/README.md) did not establish a rounding fix. The candidate remains unmerged/default-off; its conditional whole-run saving is only about8.6s, so further open-ended HC tuning is deprioritized.** CanonicalR generation/ownership, previous coefficients, in-place reads-before-write and persistent boundary copies remain required. No expert-precision epoch or per-sequence expert-version record is warranted for already-computed canonicalR.

**Typed transport is a possible follow-up, not64s of free conversion removal.** [ggml-cuda.cu](../../../runtime/deps/llama.cpp/ggml/src/ggml-cuda/ggml-cuda.cu#L2659) decodes immutable MXFP8 weights to BF16, rounds F32 activations to BF16, computes BF16 output with F32 accumulation, then promotes the already-rounded output back to graph F32. Conversion kernels at [convert.cu](../../../runtime/deps/llama.cpp/ggml/src/ggml-cuda/convert.cu#L828) implement these boundaries. Retaining typed BF16 values between consumers that already round to BF16 could avoid round-trip storage without changing values; HC/RoPE consumers that actually require F32 cannot silently consume a changed arithmetic path. All BF16→F32 plus activation F32→BF16 classes sum42.461s, but are an upper candidate pool, not an eligible-node count or predicted saving. The14.036s strided conversion includes the already-integrated output-A fix; it is required conversion work, not the removed F32 packing API. Weight decode17.778s is a different immutable-owner/admission problem;13GiB bank cap is not free persistent decoded-weight space.

Selection15.199s must preserve exact512 membership and causal frontiers. Removing it by approximating keys is outside this task. No source-backed twofold whole-server claim follows from any of these boundaries. The immediate architectural decision is to establish whether raw-ring per-row publication is the dominant remaining host dispatch source, while leaving the failed HC candidate isolated, rather than tuning another small arithmetic epilogue.
