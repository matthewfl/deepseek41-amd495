Current finalized dense-role census

One CPU-only nice19/single-thread scan (original handle 27533, exit 0) of finalized four128k-selector-hip-profile-v4. Exact closure: 87647 calls and 273941342416 ns, equal to correlated-analysis.json dense_GEMM count, duration sum and union. CSV sizes/mtimes were stable. No old seconds, FLOP proxies, clock/power normalization, GPU/build or library tuning.

|Role|Calls|Current instrumented kernel seconds|
|---|---:|---:|
|Q B|5220|55.723862|
|Output B|5220|52.591697|
|Output A, eight groups|41760|46.943151|
|HC coefficient F32|10688|35.971836|
|Shared gate/up|2610|26.470864|
|Engram WKV|512|20.645637|
|Shared down|1305|12.068459|
|Q A|5220|7.870848|
|Attention KV and compressor projections|7260|6.101977|
|Indexer query BF16 to F32|796|5.979163|
|Router|5220|3.298643|
|Index key and scalar projections|1820|0.274963|
|Unresolved tiny F32|16|0.000241|

Use the existing exact source/precision/grid and complete same-host-thread prepare/packed containment mechanism from ../latest-dense-role-census. In particular outputB/sharedDown use the same 5120 feature grid and are distinguished only by complete execution-stage containment. All major calls are assigned; sixteen tiny final-path F32 calls remain unresolved. KV/compressor and small index roles remain grouped. Full grid histograms, precision-specific symbols, phase counts, examples and current artifact hashes are in census.json.

Large ordinary projection kernels have BF16 operands/output and F32 accumulation; graph F32/MXFP8 metadata alone does not make them true F32 GEMM. HC coefficient GEMM is true F32, while indexer query uses BF16 operands and F32 output. The three largest projections total 155.258710 s in this instrumented run. This is current role attribution, not evidence for a new GEMM algorithm, a transferable untraced saving or a serving throughput forecast. Existing negative packing/library/constant-rematerialization controls remain applicable; this census does not reopen them.

Reproduce with bench/audit_current_dense_roles.py ARTIFACT --output RESULT. It requires successful terminal receipts and exact closure to the current correlated analyzer; it deliberately emits no source-plan TF/s proxy.
