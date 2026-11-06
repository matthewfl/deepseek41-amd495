# Latest dense census: no new large library shortcut

Completed `four128k-prefetch-copies-marker-profile-v1`:524,288fresh tokens,497.1817aggregateTPS,1054.519920s. The complete HTTP-clipped dense population is **87,647kernels /253.155254s**. The attached census closes exactly to frozen analysis.json. No GPU, build, runtime edit or new algorithm sweep.

| Semantic role | Actual calls | GPU seconds | Typical M×N×K | Prefix useful PF* | Useful TF/s proxy* |
|---|---:|---:|---|---:|---:|
|output B|5,220|50.872102|5120×2048×8192|.889947|17.49|
|output A,8distinct groups|41,760|44.406319|8×1024×2048×4096|.711957|16.03|
|Q B|5,220|43.625431|32768×2048×1280|.889947|20.40|
|HC coefficient projections|10,688|34.888232|24×2048×20480|.021357|.612|
|packed shared gate/up|2,610|25.342256|2×2304×8192×5120|.500595|19.75|
|Engram WKV|512|19.342969|25600×2048×6144|.329851|17.05|
|packed shared down|1,305|11.809808|5120×8192×2304|.250298|21.19|
|Q A|5,220|7.445756|1280×2048×5120|.139054|18.68|
|indexer query projection|796|6.105923|4096×N≤2048×1280|.016771|2.75|
|attention KV + compressors|7,260|5.748747|512×N≤2048×5120|.077526|13.49|
|router|5,220|3.288173|384×N≤2048×5120|.041716|12.69|
|index key + scalar projection|1,820|.279304|128×N×512;32×N×5120|.000696|2.49|
|unresolved tiny trueF32|16|.000235|tiny final-path grids|not assigned|—|

M=output features,N=query rows,K=input features. Smaller causal-suffix/tail grids are **included**, not discarded; typical dimensions above are not all-dispatch dimensions. *FLOPs use the existing exact checkpoint0 prefix131071×4 source plan, FMA=2. Rates divide that useful work by measured role time; they are explicitly proxies, not per-dispatch argument reconstruction or issued/padded FLOPs. Final one-token/vocabulary work is outside that FLOP scope. No rate is a universal hardware ceiling.

Roles use source shapes, precision-specific Tensile prefixes, grid/count identities and complete **same-hostthread** prepare/packed marker containment. This separates outputB from sharedDown even when tail grids collide. All major calls are inside those scopes; only16tinyF32 calls/.235ms remain outside. KV/compressor and small index roles remain grouped rather than inventing fine attribution. Full grid histograms, selected actual symbols, counts and phase closure are in census.json. Reproduce with `python3 bench/audit_current_dense_roles.py`.

The large ordinary projections use **BF16 operands and BF16 GEMM output with F32 accumulation**, despite graphF32 storage and MXFP8 weight tensors. The backend exactly decodes static MXFP8→BF16 and rounds activations, then promotes BF16 results to F32. HC is **true F32 input/weight/accumulation/output**; indexer query is BF16 operands but F32 output and selects the scalar library path. Treating all253s as one inefficient BF16 engine is incorrect.

Sources: `deepseek4_graph.cpp` build_mla_qkv_projection/build_mla_output_projection, build_shared_ffn and indexer query construction; Engram WKV builder; `ggml-cuda.cu:2663` MXFP8 BF16 pipeline. Prepared role tensors/FLOPs are under [prefill-dot-budget](../prefill-dot-budget/estimate.json). Earlier selected-role evidence is [current128k-dense-role-audit](../current128k-dense-role-audit/README.md).

## Existing mechanisms, current ceilings

- Q B/outputB ordinary rates are already~17–21TF/s. Exact-shape larger-N packing, rocBLAS/Lt screening, and CKv1/v3 controls have not shown2×. See [packing bound](../dense-projection-packing-bound/README.md) and [CK controls](../ck-wmma-dense/README.md). Repeating plain GEMM tuning is not a new architectural experiment.
- OutputA strided F32→BF16 conversion is already integrated in this run. The older exact grouped-outputA candidate also already exists (~1.24× operator, larger scratch); do not rediscover it or transfer its operator ratio directly to this44.41s GEMM slice.
- Static weights are redecoded on each operation; per-member attention projections repeat immutable conversions, while shared FFN is already packed. Yet the **entire** current MXFP8 decoder population is17.646s, not253s. See [dense constant rematerialization](../dense-constant-rematerialization/README.md) for ownership/13,673,431,040B all-layer BF16-shadow cost and existing negative controls. Required activation/result boundaries are not removed by a weight cache.
- The one positive, distinct existing library lead is [true-F32 HC Lt](../hc-f32-library-control/README.md): same24×2048×20480, zero-workspace best of4heuristics,~1.494×, exact49,152outputs and64FP64spots. It has not qualified the actual GGML HC graph/real placement/Sinkhorn/replay. Applying that ratio to this full34.888s role gives only **11.536s conditional saving** (~1.1%wall), not a server forecast. It is a useful bounded integration gate, not the1000TPS strategy.

The three largest projection roles sum138.904s. Even a hypothetical2× improvement to all three saves only69.452s under an additive bound (~532.2TPS); deleting **all** dense kernels gives only~654.2TPS. Neither is a scheduling prediction. No presently supported new dense delivery/fusion/library mechanism establishes a>50s gain while preserving the existing numerical boundaries and admitted ownership. Composition of outputA/outputB cannot simply eliminate their BF16 intermediate rounding, and four-member packing does not eliminate their useful dots. **Decision: no new broad dense experiment; retain the modest actual-HC library gate as an optional accumulated improvement, and seek the main architectural gain outside closed plain-GEMM/constant-conversion controls.**
