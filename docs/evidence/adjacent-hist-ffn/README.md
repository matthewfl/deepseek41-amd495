# Current-kernel adjacent real-histogram larger-cohort control

**Correctness passes; >=1.10x performance gate fails. No production4096 profile expansion follows.** Current BN128 kernels improve the complete routed primitive by approximately2–9% in these paired populations, with window drift. This does not establish a large FFN strategy or a serving TPS gain.

One original shared-lock/GDB runner80428 and its inferior exit normally/0. Shared GPU flock is released, all child PIDs/PGIDs retired before release, and no GPU job remains queued. Host source compilation uses the frozen current four-GGML library bank; no device kernel or production implementation is changed. HIP DSO SHA256`02bcab3fbd4aaf120c1c37671a86a0238f11869e8fd08514f091f8cc09ed438c`; `ldd -r` resolves the private copies with no undefined/not-found symbols. Plan, full input/library/payload pins, raw GDB output, completion and analysis are preserved here.

## Matched work and historical provenance

Retained adjacent packet histograms are positions126976 and129024 from `four128k-reuse-diagnostic-v1/route-histograms`. The first has8192 rows/four2048 members; the final packet has8188 rows/four2047 members. For each layer0/8/14/20, format tables and epochs match across the pair. Native experts are8/9/14/0 respectively. Native route fractions are about19.3%/24.3%/47.3%/0% across the joined pair; exact counts are in plan.json.

Deterministic heap construction preserves each original expert count exactly and independently checks six unique experts per token. Original per-token identities, activations and adaptive payload versions are unavailable. The weights are deterministic finite synthetic compact IQ2_XXS/Q2_K payloads plus authentic six-address native payloads from the maintained official layer0 extraction, mapped in native-format-ID order. These are mechanism fixtures using representative historical counts, not authenticated live-model replays.

Both plans borrow the SAME4095-row input/ID/routing/shared tensor per stream, pointer table, format table and ALL payload owners. Baseline views the first2048 and remaining2047 rows, packs four streams separately for each tile, executes two complete routed bulk calls8192+8188, then scatters outputs back to the original per-stream positions. Joined mode packs four4095-row streams, executes one16380-row bulk call and scatters to the same positions. No row or routed expert operation is omitted or recomputed. Routing values, zero-weight routes and shared additions are identical per row.

All384 compact owner sets and all48 authentic native owner sets remain allocated across every case and both plans. Native-format pointer assignments change only between layer cases. There is no candidate-only persistent prepack, expanded weight representation, precision change or reduced-payload bank.

## Complete routed-operator results

The timed scope includes actual GGML concat packing of inputs, IDs, routing and shared contributions, grouping, conversion/gather, GU/activation, native hidden rounding/conversion, down, route combine/shared addition and output scatter. It excludes graph construction, allocation/upload, historical-ID reconstruction and validation. Weights and synthetic input/source metadata are prepared once and retained identically. The shared contribution is PRECOMPUTED, as in the maintained bulk fixture: shared dense FFN G/U/down arithmetic, router, attention and HC are outside this primitive. These times therefore are not the inclusive engine packed phase or an end-to-end full-FFN serving rate.

HIP graph capture follows successful eager output checks and warmed actual paths. Each arm receives >=2s matched warmup. Each round is ABBA; every window runs >=1s and >=3 complete graph replays. There are two rounds per layer. Events cover each ENTIRE graph; baseline's graph contains both chronological FFNs. Means combine equal-arm calls within each round. No SDK kernel profiler or cross-run timing rescaling is used.

| Layer | Baseline two calls ms, rounds0/1 | Joined ms, rounds0/1 | Speedup rounds0/1 |
|---|---:|---:|---:|
|0|491.761 /491.043|458.326 /464.096|1.07295 /1.05806|
|8|508.174 /505.193|481.680 /463.357|1.05500 /1.09029|
|14|513.310 /524.486|499.077 /483.882|1.02852 /1.08391|
|20|479.472 /486.693|469.910 /455.182|1.02035 /1.06923|

Predeclared gate was >=1.10x at BOTH layer0 and14, BOTH rounds agreeing; layer20 is a regression control. Neither primary case meets the gate in either round. Do not promote the most favorable window or average populations into a false pass.

Measured operator row rates span31,231–34,163 rows/s baseline versus32,821–35,986 joined. These are **one-layer routed-operator rates**, not model or server TPS. Nominal selected-route dot work is `6*5120*2304*6*16380=6.9561483264 TFLOPs` per complete paired population; this counts selected routes, including zero routing coefficients, and excludes padding/codec/scalar work. Dividing that numerator by same-round complete time gives13.263–14.508 nominal TFLOP/s baseline and13.938–15.282 joined. These are complete-primitive useful-work rates, not individual GEMM rates, matrix busy percentages or physical bandwidth.

Semantic graph nodes fall86→45; actual captured HIP nodes64→32. Those counts describe graphs, not an additive timing attribution. Halving graph dispatch nodes does not establish a correspondingly large runtime gain.

## Numerical and ownership checks

For EACH layer, all83,865,600 F32 output words compare bitexact, NMSE/maxabs0, before capture/timing and after fresh poisoned-output captured replay. This preserves each row's native input/hidden precision boundaries and canonical compact BF16 hidden rounding through the unchanged production kernels. No new tolerance is needed to excuse an arithmetic difference.

Both plans' output owners have leading/trailing guard rows (16 guard rows total) checked after timing/replay. Full source input/IDs/routing/shared/pointer/format checksums match before/after each case. All compact/native GPU payloads are fully read and checksummed before/after the suite, with identical owners throughout. CPU file hashes pin all288 native source payload files. Finite/nonzero output energy is required. No independent model-quality claim follows from synthetic-input differential equality.

The graph-owned tensor buffer is11,210,320,128B and includes BOTH arms and their scratch simultaneously; this is a fixture allocation, not a production workspace floor. Separate complete131200/4096 metadata proof remains in `../profile-128k-owner-sizing`.

## Decision and reproduction

Memory feasibility is established separately, but larger-N alone fails the required performance gate with current native packet/cached-selector kernels and real adjacent count distributions. Keep production context/coordinator/4096 preflight unchanged. No kernel geometry sweep or another server startup follows from this result.

Prepare/compile uses `bench/prepare_adjacent_hist_ffn.py` and the recorded host compile command in plan.json. Run `bench/run_adjacent_hist_ffn.py` only in an authorized GPU interval; it pins dependencies, checks CPU `ldd -r`, acquires the shared lock and executes bounded GDB with descendant cleanup. `bench/analyze_adjacent_hist_ffn.py` reproduces analysis offline. Cache `/home/llm-server/.cache/ds41-runs/adjacent-hist-ffn-v1` retains histogram binary inputs, generated maintained weight-loader include, fixture and compile log. An initial host link failed for missing unversioned library aliases; aliases were fixed before GPU execution without source/kernel changes.
