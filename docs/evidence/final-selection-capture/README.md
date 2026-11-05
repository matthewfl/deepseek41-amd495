# Final-selection diagnostic hook

Opt-in instrumentation, not a throughput benchmark. No GPU/model run was performed for this patch.

## Launch contract

Use the next explicitly authorized diagnostic server run, with its normal qualified profile and four actual128K requests:

```sh
mkdir /absolute/fresh-selection-directory
export LUCE_DS41_FINAL_SELECTION_CAPTURE_DIR=/absolute/fresh-selection-directory
export LUCE_DS41_DIAGNOSTIC_UNTIMED=1
```

Do not enable either variable in benchmark launchers. Capture performs extra D2H, fence and file IO after the existing attention graph completion; timings from this run are instrumented. No new kernel or graph node is inserted. Environment off adds no allocation/copy/fence/file IO. Directory must exist; use a fresh directory for every process/run. Do not continue a directory after a failed capture.

## Actual ownership and query mapping

The current cohort calls `step_impl` per member, passing that member's `cache_` into `deepseek4_prepare_adaptive_prefill_layer`, which calls the same layer-range attention implementation. `&cache` is therefore a stable distinct member/cache identity during this run, not a selected KV ID or layer-local graph pointer. The boundary supplies the actual request hash; legacy nonboundary calls record0. Slots0..3 map cache addresses in metadata/filenames. Control is execution-owner-thread only; no parallel GPU-owner support is implied.

After successful attention graph computation at each actual index source, read the canonical `index_selection.rows` carrier. Validate the original first/count/strides, original tensor extent and backend-buffer extent BEFORE shifting its copied header. The original tensor/owner remains alive until the diagnostic fence. No graph tensor or cached pointer is rebound.

For graph query positions `[position,position+tokens)`, capture exactly `[65024,65536)` and `[130560,131072)` only when that complete512-query window fits this graph. A2048-query member chunk ending at either frontier qualifies. Carrier column offset separately uses the band's `selection_first`; query position comes from actual `kv_start`. Only first512 I32 entries per query are copied, not candidate blocks. Scorer causal visibility is `(absolute_query_position+1)/ratio`, verified against ds4-indexer.cu. Each row is checked distinct/nonnegative/below this bound before output.

## Bounds and errors

One1MiB host-backend allocation per capture, freed before the next capture; current admitted HIP host allocator tickets/locks it. Reject CPU-buffer fallback explicitly. Queue512 row copies asynchronously, then diagnostic backend fence, then write. No tensor/backend/cache pointer retained after helper return. At most4 cache owners,40source IDs and2frontiers:64MiB total output for actual8sources, no accumulated numeric staging. O_EXCL-style claim skips EEXIST only; other claim errors fail clearly. Any allocation/validation/write failure fails the diagnostic, keeping its claim as incomplete evidence.

Files `stream-N-source-L-frontier-F.i32` are packed little-endian/native x86I32 `[512,512]`. JSON includes request hash/cache identity, source layer, ratio, graph query base/count, captured absolute query start, frontier, carrier shape/stride, candidate carrier count and raw-window-excluded flag. Preserve external launcher/model/library/prompt identity manifest and SHA256 files after capture. The frontier metadata is compression count at the window end, not selected-ID maximum or query index.

Expected actual checkpoint sources `[2,8,14,20,24,28,32,36]`; ratios2 at2/8/14 and1 at20/24/28/32/36. For an execution retaining both windows at all sources this would be64 pairs; the actual causal-pruned four128K run instead requires44 pairs, as derived below. For every execution-plan expected pair, claim-only or missing pairs mean incomplete coverage, never zero overlap. Check every request hash maps consistently to a distinct stream, query starts65024/130560, shape512×512, bytes1048576, causal validity and source ratios. Parent's offline coverage analyzer owns aggregate validation/overlap calculation. Do not assume this hook captures raw-window rows; derive/measure those separately.

## Local checks

`c++ -std=c++17 -Wall -Wextra -Werror tests/selected_id_capture_plan_test.cpp -o /tmp/selection-plan && /tmp/selection-plan` passes boundary/partial-window tests. Full actual graph translation-unit syntax check uses the current production compile-command flags, with only source/include paths redirected to this worktree. No ABI changes, new source TU or HIP rebuild required; rebuild the graph CPU object/common archive/server coherently before a diagnostic launch. Actual GPU copy/file-output behavior remains pending the authorized run.


## Corrected actual four128K execution coverage

The initial64-pair expectation was too broad. This is an explicit execution-plan correction, not treating missing evidence as success. `execution-plan-four128k.json` records every source/window, expected status and exclusion reason. Reproduce with `c++ -std=c++17 tests/selected_id_capture_coverage.cpp -o /tmp/coverage && /tmp/coverage`; this directly calls production `ds4_prefill_layer_rows`, `ds4_prefill_suffix_slice`, `ds4_prefill_kv_only_band` and capture-window planner. It asserts44 expected pairs. No model/GPU operation.

Actual cohort initialization (`adaptive_prefill_stager.cpp` around849) passes checkpoint0 even if request metadata describes a feature checkpoint. Endpoint in `step_impl` around518 is therefore final prefix131072. Official40layers/SWA128, last KV source20, causal-tail and KV-only enabled imply:

|Source|Retained query first|Cutoff suffix first|64K window|128K window|
|---:|---:|---:|---|---|
|2|0|126080|captured|captured|
|8|0|126848|captured|captured|
|14|0|127616|captured|captured|
|20|0|128384|KV-only: no selected-query output|captured|
|24|128896|128896|query cone pruned|captured|
|28|129408|129408|query cone pruned|captured|
|32|129920|129920|query cone pruned|captured|
|36|130432|130432|query cone pruned|captured|

The64K graph for source2/8/14 is position63488,count2048, containing queries65024..65535. Cut20's same band ends65536<=128384, so `kv_only_prefix` is true and no index-selection publication is required; hook skips it correctly. Later sources have zero intersecting query rows. At128K the final2048 band is129024..131071; source36 clips to130432,count640 and still contains the full130560..131071 window. Every earlier source likewise contains512queries. Four streams yield4×(3+8)=44 complete pairs. The excluded20 pairs must appear as explicit plan exclusions, not missing-data overlap zero. No pruning or runtime behavior is changed to manufacture extra observations.

If launcher changes causal-tail/KV-only flags, checkpoint or endpoint, regenerate this plan instead of applying44 blindly. This captures real selected IDs near64K only for source2/8/14; it cannot establish64K overlap for unexecuted consumer queries.

## Real-run endpoint correction (supersedes131072 query-end assumption)

The first diagnostic finished normally with12valid64K captures and zero128K captures. This is a hook coverage defect, not missing selections in the model. Actual server log line316 reports `prefixes=131071,131071,131071,131071 ... history=131072`; `deepseek4_seq_engine.cpp` around485/512/608 deliberately sets `prefix=int(prompt.size())-1`. The final prompt token is forwarded later by gathered target execution to produce logits. Therefore no bulk attention graph contained a query with absolute position131071, and the previous required window `[130560,131072)` never fit.

Fix: owner-thread scoped diagnostic context carries the ACTUAL member `prefix_` through `step_impl` into the graph helper. It restores prior endpoint on all returns/exceptions and retains no object pointer. At context target131072, actual query end131071 produces `[130559,131071)`;64K stays `[65024,65536)`. Filename/context_frontier stays the requested target131072, but JSON separately records `actual_prefill_query_endpoint=131071` and `query_end_exclusive=131071`. `compressed_frontier_at_window_end` now derives actual query end/ratio. A much shorter request cannot masquerade as128K: shortening is accepted only by at most one token.

The regenerated helper CPU plan uses endpoint131071 and true2047-row final chunk, and still expects44pairs. Source36 final clipped graph has639queries (`130432..131070`), containing the requested512. CPU regression explicitly proves old target window fails and actual window fits; scoped endpoint restoration passes. This patch makes no model/pruning/sampler change, and the omitted final prompt token is not falsely counted as a captured bulk query. Parent must update offline validator to use explicit query_end_exclusive, preserving target label. Full graph/stager TU syntax rebuild and actual corrected diagnostic remain pending parent release; no GPU/model restart performed here.
