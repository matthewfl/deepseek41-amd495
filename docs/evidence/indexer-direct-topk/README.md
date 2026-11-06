# Removing the indexer score CONT: qualification control

Production remains unchanged. Proposed narrow graph edit: on the unranked ordinary scorer branch in `runtime/src/deepseek4/deepseek4_graph.cpp` (currently2311), pass `scores` directly to top-k. Preserve candidate restriction/mask output (`ranked`) and binary-indexer branch. Assert the score is the fresh contiguous F32 DS4_INDEXER_SCORE output. The old9.036s score-to-topk gap is an upper bound, not measured copy service or a forecast of savings.

## Source ownership and mutation proof

`ggml_ds4_indexer_score_mapped_impl` in ggml.c allocates a fresh F32 `[logical_rows,n_scored]` result with no view source. `ggml_cont` always duplicates into a CONT node even for contiguous input. `ggml_top_k` allocates a separate I32 result and links the score as src0. The CUDA dispatcher takes `const float *`, and the generic radix fallback copies keys into its own pool scratch before sorting; it does not sort source keys in place. Specialized radix/network paths likewise consume const keys and write indices separately. TOP_K is absent from `ggml_op_can_inplace`. GGML's allocator tracks source consumers, prohibits reuse of output-marked parents, and only attempts parent reuse for explicitly allowed inplace operations.

Removing CONT retains the producer dependency directly; graph expansion still visits the scorer. Diagnostic `retain_indexer(scores,...)` is applied before this decision, so score capture flags/names survive. Other score readers (candidate construction) remain graph dependencies. Same-stream top-k completion precedes legal score-storage reuse. Candidate-masked output is unchanged. This is not an authorization to bypass CONT for arbitrary strided/view score tensors.

## Actual graph fixture

`bench/check_indexer_direct_topk.cpp` constructs real GGML score-only, scorer→CONT→top-k and scorer→top-k graphs, with identical producer/input addresses. Both full graphs also consume scores through `ggml_sum_rows`; source and selected outputs are retained. It asserts source/copy/index storage are distinct, compares every source bit before/after compute/replay, all selected I32 words and second-consumer output bits. It externally captures each complete graph after warmup and checks two replays. Allocations use actual context buffers; this tests stable owners/capture and source semantics, not every serving gallocr reuse topology. Source allocator proof above covers the removed dependency's lifetime.

Representative late-context input: F32 query `[128,32,2048]`, F32 head weights `[32,2048]`, F16 keys `[128,65536]`; genuine ordinary masked scorer at absolute position129024/ratio2, top-k512. A separate small mapped-F32 scorer case exercises that constructor. Synthetic score tables of1024/2048/8192/65536 columns and4 rows exercise random values, equal keys, NaNs, ±infinity and ±zero. Equality is exact backend-to-backend selection-word equality, not an assertion of a universally specified NaN/tie ordering.

Both native and normal CUDA host-spill GraphBuffer owners are tested. The mapped mode uses `ggml_backend_cuda_set_host_spill` to select a legitimate CUDA buffer, validates host/device pointer attributes and checks cleanup returns mapped bytes to zero. This is mapped graph storage with native-first temporary pool, not a claim both graph and pool match production mapping.

Whole-graph HIP event and synchronized CPU wall timing includes scorer, top-k and the identical second consumer; two ABBA rounds are reported. No standalone-copy time is used to forecast server speed. Retained copy storage exists in both arms, so this does not measure allocator floor savings.

## Dispatch corrections retained

The first large case mistakenly used mapped-row F16 queries, which selects scalar fallback rather than serving prefill. GDB61281 was deliberately terminated; its log is preserved and no timing is qualified. All smaller edge cases had passed. Corrected F16 ordinary-prefill run16662 passed, but its trace was `<true,false,true>` (uncached-B/F16), not the serving F32 cached-B path. Final source uses F32 queries with the same exactly representable dyadic input values. Final one-score SDK trace confirms `ds4_indexer_score_wmma_m32_prefill_kernel<true,true,false>`, WG256/grid threads `[131072,64,1]`, zero scratch,144VGPR. No kernel implementation was changed to obtain this dispatch.

Run `python3 bench/run_indexer_direct_topk.py --run --runtime <immutable-runtime-directory> --output <new-directory>` under the normal shared GPU exclusion. Original artifacts are `~/.cache/ds41-runs/indexer-direct-topk`; linked DSOs are the immutable `four128k-ring-spans-marker-profile-v1/runtime` snapshot, with ldd and SHA256 receipts. Production edit awaits result review.

## Final qualified result

GDB50569 exited normally. Final one-score trace is explicitly the serving F32-query/cached-B specialization `<true,true,false>`; this distinguishes it from the retained F16 qualification. Both owner modes pass every edge table and small mapped scorer, every134,217,728 large score word and1,048,576 selected word, second-consumer equality and two capture replays per arm. Four alternating timing samples per arm:

| Graph backing | CONT median GPU ms | Direct median GPU ms | Whole-operation ratio |
|---|---:|---:|---:|
| Native |108.428196|105.2720905|1.02998x|
| Normal host-spill mapped graph |124.888313|105.448776|1.18435x|

Synchronized CPU medians are108.438732/105.278727ms native and124.897756/105.459262ms mapped. These are complete scorer→top-k graphs including the identical second-consumer reduction, not isolated CONT time or production gain. No precision change: both arms use the same F32 query/scorer and identical library/kernel dispatch, including native input F16 keys. Relative score/selection equality is the numerical gate; this is not independent model-quality proof. Raw qualified logs, runtime hashes, serving dispatch CSV and JSON receipt are committed.

## Production graph edit and maintained stager gate

The production edit removes CONT only for the unranked fresh score path, asserting DS4_INDEXER_SCORE/F32/contiguous/no-view; ranked candidate restriction remains unchanged. Both ordinary and mapped score constructors return that same op/type/layout. Binary-indexer handling, the early identity prefix and first_scored slicing/concatenation are untouched.

Current-archive paired builds compile the maintained `tests/runtime/prefill/check_stager_executor.cpp` (it includes actual graph.cpp) against copied identical common archive and GGML DSOs. Baseline graph source comes from58dacfba; candidate differs only in the scoped CONT removal/assertion. No HIP kernel rebuild. Initial host setup failures (output filename colliding with source-overlay directory; duplicate dump env key) occurred before inference and were corrected without changing source math. The inherited rows512 canonical-policy configuration then failed baseline preflight: current production supports1024/2048 conditional policy. This receipt is retained; the supported2048 configuration is the qualification.

Final driver87525 exited0. Both GDB inferiors exited normally for ratio2/hot3 (three native4 and three compact16 experts), four requests,2048+2048+6 bands. Existing full cache/state/features/HC/journals, mixed authority, cancellation, ordinary exclusion and owner-refund checks pass with unchanged thresholds. Both complete179,138,344B state dumps have SHA256 `32a1fda9f83e6633cae6f15a86baa46d01b3357ec960ae260f0c6bc39da8bd50`. Canonical phase highwater/cap are identical2,617,640,576B. Logs/commands/env/hashes are retained under `stager/`; large binary dumps remain in the artifact directory.

This is a correctness gate, not a performance comparison: an unrelated native profiling orphan briefly overlapped the baseline before the parent terminated/reaped it. PIDs489842/489867 were confirmed absent during candidate execution. No stager elapsed-time speedup is claimed. The separately qualified model-free whole-score operation above supplies the timing evidence. No full-model numerical/serving performance result is claimed.
