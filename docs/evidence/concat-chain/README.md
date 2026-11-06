# Actual GGML CONCAT owner discriminator

Both SDK7.14/GDB jobs exited normally, full 41,943,040-element output matched the four normalized output planes bitwise, and physical tickets refunded. No model, backend rebuild, custom device kernel, packer implementation, or allocation-pressure trick.

| Owner arm | Entire target ms | Six copy APIs sum ms | Copy kernels |
|---|---:|---:|---:|
| Actual mandatory provider/native graph allocation | 5.095830 | 0.018070 | 6 (3.338566 ms sum) |
| Legitimate locked mapped CUDA graph allocation, explicit bank physical ticket | 18.957089 | 18.651279 | 0 |

Mapped arm pointers report HIP type1, same host/device VA; native type2, null host VA. Mapped arm uses the existing normal spill allocation owner (`hipHostMallocNonCoherent`, lock and backend free), forced by its supported policy carve rather than consuming memory. Its explicit 1GiB ticket is conservative, not measured exact graph bytes. Provider automatic placement ignores manual carve and is driven by native-free headroom, so the mapped arm intentionally detaches the provider for allocation and carries the explicit bank ticket. This is an owner/copy-service discriminator, **not** proof the full production arena chose this owner. Small test graph metadata/host reference vectors are not a production coverage claim.

Four F32[5120,2048] RMS+weight nodes feed exactly three nested dim1 CONCATs. Actual backend RMS/multiply fusion fires. Contiguous concat issues six D2D calls with source-contract sizes 40,40,80,40,120,40 MiB (360MiB copy payload/720MiB reads+writes). SDK API trace does not record arguments: sizes are established by checked graph tensor shapes and current concat.cu, not falsely inferred from its CSV. Native copy kernels appear in the kernel trace; mapped copy API calls block for milliseconds without copy kernels or SDK memory-copy activity. This supports an owner-sensitive synchronous service path but does not independently prove CPU blit implementation or physical DDR traffic.

Capture/replay explicitly disabled to expose node calls; graph computed once to warm, then one matched target execution. Full readback/validation outside marker. These are instrumented single windows, not sustained performance/thermal claims. Same frozen ring-spans runtime DSOs, SDK7.14 runtime first in LD path after GGML DSOs. `run.sh` records exact environment. First compile private-constructor error retained; corrected compile and both runs terminal0. No kernel tuning.

## Production implication / next gate

Nested concat costs nine member-equivalent source copies, while one packed buffer with four disjoint destinations needs four. At this one mapped window the theoretical byte-proportional reduction of copy service is 5/9×18.65≈10.36ms, **not** a validated whole-run saving. Existing contiguous CPY also calls the same D2D API, so four CPYs reduce bytes but retain the owner-sensitive API path. Existing concat contiguous-flat device kernel is a bounded alternative control, preserving dimension guards (including large-index limits); do not implement a general packer before parent review. Need production buffer ownership receipts or matched actual stager allocation to attribute the full-run 22.04s packed holes causally.

## Scores CONT source audit (no implementation)

`deepseek4_graph.cpp` selection constructs DS4 indexer scores as a fresh contiguous F32 2D tensor (ggml.c shared mapped score constructor). The unmapped candidate-mask branch inserts `ggml_cont(scores)` before top_k. Contiguous same-type CONT uses D2D copy in cpy.cu. CUDA top_k/radix accepts `const float*` and creates separate I32 output; no score mutation found. This makes the 9.56s observed score→selection gap a concrete copy hypothesis, not a proven saving. Direct source bypass still needs tie-order, mask/other backend branches, alias lifetime, diagnostics and actual graph allocation checks; no score bypass was made or GPU-tested here. Kept fixture narrowly on six CONCAT calls to avoid scope expansion.
