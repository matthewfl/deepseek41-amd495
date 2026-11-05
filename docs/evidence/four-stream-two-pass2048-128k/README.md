# Four fresh128K streams: canonical2048 and two-pass attention

**401.849 aggregate prompt TPS**, 524288 fresh tokens in1304.689 seconds. All four131072-token prompts completed one output each; no cached prompt tokens. Actual four-member cohort2048/history131072, configured401408/four slots, full six expert routes and existing numerical policy. No clock/power change. All expert baselines resident; no demand IO waits, process swap or missing groups. Native launcher/controller exited0. This is a completed serving measurement, not kernel extrapolation.

The1600TPS target requires327.68 seconds and a further**3.982×** throughput gain. Per-stream rate is100.462TPS. Relative to the separately measured one-stream128K baseline331.042TPS (older1024 runtime), retention is30.35%;60% retention would require794.500aggregateTPS. These versions differ, so this is a planning comparison rather than isolated batching efficiency.

The previous2048/fused-attention four16K screen measured443.188TPS; this128K/two-pass result is9.33% lower. Context length, changed attention and observed expert mix are confounded. It does NOT measure the two-pass full-engine gain or a context-only penalty. Its actual operator improvement remains separately qualified1.354×.

Post-load physical admission passed with28,376,510,464bytes available and8GiB host guard. Concrete preflight selected2048, cap2,617,647,104bytes, CPU4825.604ms. The controller's copied stop_reason text says“short diagnostic”; actual arguments and summaries unambiguously showfour128K, and clean termination occurred after all completed responses.

Raw run: `/home/llm-server/ds41-benchmarks/prefill1600/cohort2048-two-pass-four128k-v1`. Next: bounded installedCK WMMA projection control, then marker/kernel profile of actual2048 serving path. No completion notification sent.
