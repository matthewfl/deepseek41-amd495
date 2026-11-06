# Four-member prepare/output projection batching: precise remaining scope

Source/profile-only final check. No build, GPU test, runtime mutation or new graph implementation. This updates the earlier16K `dense-projection-packing-bound` with the current4×128K fused64 profile; it does not repeat its proposed architecture as new work.

## Current eligible cost

Fresh CSV census uses completed HTTP scope and containing `prepare_member` / `packed_compute` marker intervals. The selected-role audit already source-checks BF16 global gridX1280→Q_A,32768→Q_B,1024→each output-A group,5120→outputB within prepare,25600→EngramWKV. In packedFFN the same5120 shape is shared down, so phase separation is mandatory. No time is assigned from library name alone. Attached `census.json` retains all observed grid bins; `tools/analysis/census_dense_prepare.py` reproduces it.

|Named eligible operation|Calls|Current kernel seconds|
|---|---:|---:|
|Q_A|5220|6.954233199|
|Q_B|5220|43.724552959|
|output-A, eight groups|41760|44.273053849|
|outputB|5220|51.506816576|
|EngramWKV|512|19.305647736|
|**Named eligible GEMMs**||**165.764304320**|

Q_A+Q_B is50.678786158s; output-A+B95.779870425s. All prepare dense is212.012015978s, which also includes HC, scalar index query, KV/compressor/key and other shapes—not all eligible projection work. Already-packed dense is42.007253144s. Prepare MXFP8 weight decodes total16.647231289s, versus1.130336461s in packedFFN. These are kernel sums, not complete graph intervals or CPU launch cost. Full profiling wall1128.678s; no claimed ability to delete165.8s of useful dots.

## What8192 controls did and did not test

|Prior control|Exactly tested|Outcome / limitation|
|---|---|---|
|`ck-wmma-dense` v1/v3|Q_B32768×N×1280 and outputB5120×N×8192, N2048 and8192, already-BF16 A/B, F32 accumulation, BF16 output; matched rocBLAS baseline|Q_B23.67→23.65TF/s (v1 control); outputB19.61→20.78TF/s (~1.06×). No material4×column rate gain. CK alternatives lost. **Pure GEMM**, no MXFP8 conversion, graph prepare, attention, stream split, bank or metadata.|
|`ggml-qb-workspace`|Actual MXFP8 Q_B N2048 whole conversion+GEMM+restore and isolated GEMM, native and production-like mapped graph/pool owners; actual symbols/oracles|Negative placement discriminator, sustained~9ms; earlier26TF firstburst not sustained roof. **Not N8192** or four-member graph.|
|`prefill-bf16-lt-screen`|Same-precision whole conversion/GEMM/restore for Q_B N512/2048, outputB N2048, heuristic screen|Lt lost representative cases. No N8192 whole graph/control; no universal algorithm impossibility.|
|`grouped-mxfp8-batched-2026-11-04`|ONE member's eight output-A matrices, each different weight, strided-batched group count8 atN512/2048; actual MXFP8 decode+permuted BF16 cast+GEMM+F32 restore|N2048~1.24× component gain with bitexact output; N512 regressed. Sequential rather than cross-library ABBA. Does **not** test four-stream same-weight N8192.|
|Current output-A strided conversion|Integrated elimination of repeated pitched-copy preparation using original source layout|Already in current runtime/profile; **not** a new batching saving. Do not re-add the old host-copy gap.|

No matched N2048→8192 control was found for Q_A or EngramWKV. Their entire combined current cost is26.259880935s. No actual four-member prepare/output graph has been tested. Therefore it is incorrect to claim whole four-stream graph batching was experimentally ruled out; equally, the absence of that test is not evidence it will be materially faster.

## Real dependencies and retained owners

Current actual cohort scheduler calls each member's whole prepare graph, then packs the four ready FFN segments into8192 rows. A projection batch would require splitting **inside** that prepare, rather than wrapping four existing calls:

```
member Engram reads + HCpre/collapse
    → normalized member inputs
    → packed Q_A → per-member F32 Q-LoRA norm → packed Q_B
    → split Q into independent member RoPE/QAT/index/cache update/attention
    → gather independent contexts
    → output-A (eight distinct groups, columns may stack members)
    → packed outputB → per-member HCpost/FFNpre
    → existing packed routed/shared FFN
```

KV/compressors and source-layer index selections are still member-local and follow existing causal-cone/query-row plans; no cross-stream KV sharing is permitted. Per-layer/row irregular suffixes need real segment offsets, not four assumed equal2048 slices. Dense constants are immutable model tensors, independent of adaptive expert version publication; retain actual source/GPU-read owners without introducing per-sequence expert precision bookkeeping.

Q_A's small output is only40MiB for1280×8192 F32. Q_B output is1GiB for32768×8192 F32, with512MiB BF16 result staging plus80MiB decoded weights before restoration. Per-stream Q normalization/RoPE/QAT must still execute with exact existing BF16/F32 edges. Four contexts likewise total1GiB; output-A's eight-group lowrank results total256MiB and outputB F32 output160MiB. These are overlapping lifetime concerns, **not** a sum of all planes as one obligatory peak: last-use/reuse can reduce them, but current single-member attention peak does not prove the new phase fits. Retain graph/capture and allocator owners until actual stream fences; new typed phase sizing/provider high-water proof is required before admission.

EngramWKV consumes independent async key/history buffers. Packed6144×8192 F32 keys total192MiB, and25600×8192 F32 WKV results800MiB (plus400MiB BF16 output staging,300MiB decoded weights). Keys must actually be ready for each admitted member before joint compute; a batch cannot reuse one stream's key rows/history for another. Current async read cancellation/source leases must remain safe, with fairness/latency consequences explicitly measured. A limited outputB-only seam retains256MiB lowrank inputs and160MiB output rather than all Q/context planes, but its existing pure-GEMM gain is only~6%.

## Decision and ceilings

Four-member packing could amortize repeated constant-weight decode and launches, and might improve untuned roles. It does not reduce2MNK useful work. At most~12.49s of prepare weight decoding would disappear under an **optimistic**3/4 removal assumption; actual packed/tail/source scopes make this an upper proxy, not established savings. Do not count those16.647s again inside the165.764s GEMM budget.

The two largest simple matched roles Q_B+outputB total95.231s (~57% of named cost), and their measured N8192 GEMM controls show no major rate gain. Transferring the~1.06× outputB result would save only~2.9s there. Even deleting all Q_A+Engram compute saves only26.26s, an unattainable zero-compute upper bound. Grouped output-A's old1.24× result is a different axis/scope and cannot be projected as four-stream speedup. A >50s win requires a large unmeasured compute improvement across multiple roles or elimination of other real boundaries; current controls do not establish it.

**Recommendation:** close without a new GPU/build or broad cohort rewrite. Complete four-member graph packing remains untested, not universally disproven, but no likely-material benefit currently justifies its new projection phases, retained owners and bank/cancel/sampling obligations. Revisit only with a source-identified operator gain or a validated matched whole-operation8192 discriminator whose potential exceeds these bounds. Preserve all current precision, power, expert policy and causal ownership.
