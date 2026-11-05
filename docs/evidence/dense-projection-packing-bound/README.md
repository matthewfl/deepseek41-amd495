Shared attention projection packing: source/profile bound (2026-11-05)

The actual marker profile is FOUR16K requests,173.028s instrumented wall; the separate four128K serving result is not the same timing population. Profile source: `cohort2048-two-pass-marker-profile-v2/{analysis,phase-analysis}.json` and its retained kernel CSV. Dense GPU sum35.9029s splits into prepare_member30.1746s and already-packed FFN5.7281s. prepare_member covers72.6941s GPU within92.0484s host ranges; host ranges include waits/synchronization and are not independent CPU work or all projection time.

Exact projection matrix roles, per2048-row member, FMA=2:

|role|K|output rows / independent groups|useful GF/execution|
|---|---:|---|---:|
|Q-A|5120|1280|26.8435456|
|Q-B|1280|32768|171.79869184|
|KV|5120|512|10.73741824|
|output-A|4096|1024, eight distinct-weight groups|137.438953472|
|output-B|8192|5120|171.79869184|

Four-member packing quadruples columns and FLOPs; it does not eliminate dot products. KV executions/source sharing and causal-cone suffix rows remain dictated by actual layer plan, not forty uniform full layers. `build_mla_qkv_projection` in graph.cpp2469 separates Q-A/norm/Q-B/KV; `build_mla_output_projection` near2534 reshapes/permutes eight output-A groups before output-B. Current MXFP8 generic path submits output-A groups serially (`ggml-cuda.cu2916`); its ordinary strided-BLAS branch is for already-BF16/F16 tensors and does not automatically apply to this MXFP8 op.

The current CSV common full-band dense kernels include Q-A668calls/.9679s, Q-B668/5.6982s, output-A5344/7.1139s (eight calls per member projection), output-B670/6.6849s. These dominant-grid slices total20.4648s; smaller suffix shapes and other roles exist. Kernel names alone do not identify all roles; these slices are matched by exact grid/shape/count and producer. The full35.9029s also includes Engram, HC, router/shared and other GEMMs, so it is NOT all removable attention projection time.

Existing matched rocBLAS controls already test T2048 versus8192 using exact Q-B/output-B dimensions without transpose conversion (`docs/evidence/ck-wmma-dense`): Q-B23.67→23.65TF/s, output-B19.61→20.78TF/s (about1.06×). These projections are already broadly compute-limited in those controls; four-way packing has NOT demonstrated a2× dense component gain. Larger columns share weights but do not share unrelated streams' attention/KV data. CKv1 and newer v3 controls both lost, not a universal engine ceiling.

The obvious output-A batched-library control has ALREADY been tested on the exact producer: `docs/evidence/grouped-mxfp8-batched-2026-11-04` and private commit71fe83d. MXFP8[4096,1024,8] times F32[4096,2048,8], actual permuted strides, one transient BF16 decode/pack, strided-batched GEMM. Median14.9568→12.0360ms=1.2427× with full output bitexact and independent64FP64 dots exact; cold scratch66,068,480→246,632,448B. At512 it regressed. Timing was sequential rather than ABBA, so not a production gain claim. Do not repeat this exact control or spend a new graph interface to rediscover it.

Bounds using the current7.1139s output-A GEMM slice: eliminating it entirely saves at most4.11% of173s wall (1.043×); doubling it saves2.06% (1.021×). Optimistically applying the old1.2427× operator ratio to this GEMM slice saves1.39s/.80%wall. This is illustrative and mixes operator-vs-GEMM scopes; not a forecast. Even halving all dominant20.46s projection GEMMs saves only~5.9%wall, before new packing/retention overhead.

A combined projection graph must retain four-stream Q (1GiB), context (up to1GiB), low-rank output256MiB at2048×4, plus normalized inputs/Q-LoRA/KV and existing scratch. Current one-member attention maximum does not qualify those owners. The lower-memory per-member output-A/packed-output-B seam still needs a new typed phase and actual last-use gallocr proof, while output-B packing shows only modest existing-library gain. No such implementation/admission is justified by current evidence.

Recommendation: NO new GPU batching test now—the two largest simple projections and exact grouped-output-A alternative already have bounded controls. Only revisit a combined graph after a demonstrably faster operator/new algorithm establishes material benefit and actual metadata proves retained planes/fallback fit. Existing serial state/ownership and full401408×4capacity remain unchanged. No implementation, build, or GPU work performed for this audit.
