# Four-stream long-context reuse diagnostic

The run completed normally: launcher and controller both returned zero, all four fresh 131072-token requests were accepted, and no cached tokens were counted. It measured 449.469 aggregate TPS over 1166.460 seconds with opt-in diagnostic readbacks and kernel/marker tracing. This is consistent with the 450.375 TPS reference, not evidence of a speedup or a replacement uninstrumented benchmark. GPU kernel union was 1072.650 seconds; outside that union was 93.810 seconds. These are timeline coverage measures, not hardware utilization.

All 7680 baseline expert groups remained ready: no demand loads, waits, reclaim or reload. Final process swap was zero. Balanced power mode was retained. Full trace, launch/binary receipts, workload results and raw captures remain under `/home/llm-server/ds41-benchmarks/prefill1000/four128k-reuse-diagnostic-v1`; [receipt.json](receipt.json) records their hashes and measured family times.

## Capture coverage and correction

All **85 planned route histograms** were captured and validated against actual member positions, formats and route totals. Another 35 layer/band combinations are excluded by the causal execution plan. Validation requires the actual bulk prefix of **131071**, rather than the 131072-token request length; the last prompt token is forwarded separately. The original endpoint assumption caused 40 suffix-position validation mismatches. Rechecking against the authenticated preflight prefix resolved them without changing any captured data.

The **12 planned 64K selected-KV captures** are complete. The **32 final-context captures are missing**: their diagnostic window incorrectly ended at 131072, beyond the bulk query endpoint of 131071. The corrected hook uses `[130559,131071)` and records both context target and executed endpoint. CPU regression tests cover this difference. The correction was made after this run; it does not retroactively supply those missing captures. Another full startup/run is not justified solely to fill them before the smaller controls discriminate the proposed architecture.

The corrected integrated server target subsequently rebuilt successfully under the exclusive GPU/build lock with 32 build threads (session94301, exit0; log `~/.cache/ds41-runs/selection-endpoint-fix-build.log`). This qualifies compilation, not capture coverage on another model run.

## What the measurements changed

At 64K, group-two union attention adds about 52% matrix work for about 1.38× ideal KV reuse. Its compute-only batched hipBLASLt control subsequently averaged 6.006 ms per 512 queries, versus a nonmatched current-profile proxy of 5.653 ms. The trace confirms matrix-family kernels. Because gathering, masking and softmax adapters were excluded, this does not justify building that adapter. See the [qualified control](../attention-union-lt-bound/results/README.md).

The routing data exposed much hotter native experts than the earlier uniform synthetic roster: 78.6% of native routes in the first captured band went to experts receiving at least 1024 tokens. A matched official-weight native GU control therefore tested 2048/4096/8192 routes with the actual BF16/FP8 boundaries. Numerical checks passed, but total library-path time did not materially beat the current kernel. See the [native control](../native-hot-vendor-control/README.md). These negative results close specific implementations, not the 1000 TPS objective.
