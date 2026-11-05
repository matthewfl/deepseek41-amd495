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

Expected actual checkpoint sources `[2,8,14,20,24,28,32,36]`; ratios2 at2/8/14 and1 at20/24/28/32/36. Require all4streams×8sources×2frontiers=64 JSON/I32 pairs; claim-only or missing pairs mean incomplete coverage, never zero overlap. Check every request hash maps consistently to a distinct stream, query starts65024/130560, shape512×512, bytes1048576, causal validity and source ratios. Parent's offline coverage analyzer owns aggregate validation/overlap calculation. Do not assume this hook captures raw-window rows; derive/measure those separately.

## Local checks

`c++ -std=c++17 -Wall -Wextra -Werror tests/selected_id_capture_plan_test.cpp -o /tmp/selection-plan && /tmp/selection-plan` passes boundary/partial-window tests. Full actual graph translation-unit syntax check uses the current production compile-command flags, with only source/include paths redirected to this worktree. No ABI changes, new source TU or HIP rebuild required; rebuild the graph CPU object/common archive/server coherently before a diagnostic launch. Actual GPU copy/file-output behavior remains pending the authorized run.
