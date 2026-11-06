# Shared/routed prefill independence: source gate

No implementation/build/GPU test of this idea. It is distinct from the closed attention+Q_B overlap control. Search of maintained controls found no shared-expert-versus-routed-FFN concurrent comparison.

## Dependency and current barrier

`deepseek4_define_packed_prefill_ffn` in deepseek4_graph.cpp normalizes/routes each member, concatenates the normalized F32 input, then calls `build_shared_ffn` for shared gate/up→canonical clamped SwiGLU→shared down. The routed operator consumes the identical normalized concat, IDs/routing and immutable adaptive pointer/format snapshot. Neither branch needs the other's activations. In `ggml_cuda_op_ds41_bulk_ffn` (mmb-ds41-bulk.cuh), shared_out is not read until the final `ds41_bulk_combine`; all input conversion, route grouping, compact/native GU, hidden conversion and down kernels are independent of it.

Nevertheless ggml_ds41_bulk_ffn stores shared_out as src6 of ONE graph node. GGML must execute every shared projection before entering that node, and the backend launches its entire routed pipeline on ctx.stream(). An extra stream alone cannot remove the graph dependency. Capture/journal nodes consume the final combined output; their authority/lease/row identities must remain attached after the join.

## Measured opportunity and limits

Existing selected production attribution is from the older388.24TPS four128K profile, not a full latest-run shared-role census. For layer8 packed8192 at early/middle/late bands, all13 shared branch kernels (three conversion+GEMM+promotion packets plus SwiGLU) sum37.433/37.880/38.891ms; elapsed first-to-last is37.491/37.931/38.944ms. The three GEMMs alone sum30.681/31.151/31.994ms, individually17.3–19.9 useful TF/s. Shape is two2304×8192×5120 projections and one5120×8192×2304 projection.

At six routed experts/query and equal D/H, shared useful dots equal routed useful dots/6: current arithmetic census4.505355PF implies0.750893PF shared dots. Applying the selected17–20TF/s range would suggest about38–43s shared GEMM work, **not measured current full-run time**; conversions/activation add work. Even perfect hiding saves at most the shared branch's serial duration. It cannot explain a roughly600s remaining wall gap or deliver2x overall. Illustratively, the separate uniform four-stage routed counter fixture sums209.856ms; hiding a38ms shared branch would cap that combined packet near1.18x, before contention. These are different scopes and not a measured pair or server forecast.

The earlier attention+Q_B control was bitexact but1.005x concurrent, with real dispatch overlap and contention. That does not close this pair; it does warn against assuming sum/max is achievable.

## Resource and lifetime gate

Selected shared rocBLAS kernels have256 logical VGPR,51,200B LDS,128threads; canonical compact GU has253 logical VGPR,55,296B LDS,256threads. Their combined LDS106,496B fits the retained128KiB/WGP necessary bound (64KiB is per-workgroup, not per-WGP). That does not establish achieved mixed residency, fair scheduling or spare matrix throughput. Both branches issue BF16 WMMA and share package/cache bandwidth. Register allocation granularity, scheduler placement and actual overlap must be observed, not inferred from API active-block estimates.

For8192 rows, normalized input and shared output each occupy167,772,160B F32; gate/up/mid each75,497,472B F32. Each ordinary shared BF16 GEMM conversion packet additionally needs about145,227,776B for decoded weights/activation/output before library workspace/alignment. Routed bulk already owns explicit src5 scratch: compact/native input, both hidden edges, routed F32, grouping/descriptors. Concurrent graphs must not reuse storage through a serial lifetime plan. Pool/graph/provider admission must cover the actual union of live shared buffers/library scratch and routed src5 plus the common immutable input/output; do not blindly replace SUM with the present serial MAX or double-count already-live src5 storage.

## Minimal discriminating control before integration

First use a bounded model-free full shared+routed pipeline with existing kernels and authentic mixed4/16 payloads; compare serial to separate-stream execution on identical input/route/weights. Shared stays the current GGML projection/SwiGLU precision path. Routed launch must stop before its existing final combine; after events join, execute the SAME combine once with real shared output. Include all conversions, grouping, GU/down and combine in complete-operation timing, full canonical output/journal correctness and replay checks. A fake zero-shared preliminary combine followed by another add is not a valid shortcut (extra work and signed-zero/arithmetic boundary differences).

Engine implementation would require an explicit routed-core/combined-result boundary or an authenticated multi-branch executor, independent stream/context/library/pool ownership, event-ordered combine, one adaptive-version lease through both branches, capture/journal after join and fenced cancellation/retirement. The current single-stream GGML DAG and phase arena cannot gain this overlap by source-node reordering alone. No production scheduling change is proposed until a matched complete-operation gain and concurrent owner envelope exist. This is a bounded several-percent class opportunity, not the next supported2x whole-engine architecture.
