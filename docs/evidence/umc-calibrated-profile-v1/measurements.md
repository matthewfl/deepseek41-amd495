# Calibrated UMC traffic during fixed GPU fixtures

All byte quantities use decimal GB. Counters are system-wide; these are
warm replay controls, not a full-server traffic census or a new TPS result.

|Job / phase|ms/call|Read GB/call|Write GB/call|Read+write GB/s (event)|Useful TF/s (event)|
|---|---:|---:|---:|---:|---:|
|ffn / native_payload_compactGU_BIG|82.352|1.16587|0.22998|16.95|20.437|
|ffn / native_payload_compactDOWN_BIG|59.587|0.82920|0.73026|26.17|14.122|
|ffn / native_payload_nativeGU_BIG|26.261|0.20092|0.08296|10.81|17.520|
|ffn / native_payload_nativeDOWN_BIG|15.024|0.09575|0.19962|19.66|15.312|
|ffn / mapped_payload_compactGU_BIG|87.573|1.16788|0.23400|16.01|19.219|
|ffn / mapped_payload_compactDOWN_BIG|60.037|0.83227|0.73046|26.03|14.017|
|ffn / mapped_payload_nativeGU_BIG|25.612|0.20058|0.08250|11.05|17.965|
|ffn / mapped_payload_nativeDOWN_BIG|15.427|0.09571|0.19955|19.14|14.913|
|query_b_native / query_b_native_graph|9.642|0.35849|0.49180|88.19|17.818|
|query_b_native / query_b_native_gemm|7.442|0.17352|0.13427|41.36|23.084|
|query_b_mapped / query_b_mapped_graph|9.413|0.35873|0.49179|90.36|18.251|
|query_b_mapped / query_b_mapped_gemm|7.316|0.17347|0.13425|42.06|23.483|
|output_b_native / output_b_native_graph|10.392|0.34223|0.18041|50.29|16.532|
|output_b_native / output_b_native_gemm|8.707|0.21323|0.02104|26.90|19.730|
|output_b_mapped / output_b_mapped_graph|10.332|0.34266|0.18041|50.63|16.627|
|output_b_mapped / output_b_mapped_gemm|8.705|0.21271|0.02100|26.85|19.736|

The JSON retains raw total bytes, counter-window bounds and bandwidth ranges.
No throughput rates are added across stages. Native and pinned mapped arms
must be compared with their recorded owner/backing and numerical scope.
