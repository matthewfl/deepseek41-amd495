# Combined prefetch and copy-elimination confirmation: running

The immutable runtime is source bfbfe642. Main build94621 and final combined
maintained-stager92142 exited0; all179,138,344 state bytes match the qualified
reference. The frozen executable and four DSOs are hash-pinned here. Native
495714 is authenticated by its exact executable path. Launcher8441,
controller40715, sampler29591 and terminal-only analysis44750 were started;
consult the live handles/artifacts before inferring their current status.

Actual fresh-work request and final result remain pending. The last completed
full profile is466.407TPS, not a prediction of this run. Configuration/workload
are unchanged: four fresh131072-token diverse requests, capacity401408×4,
2048rows/member, exact indexer, adaptive versions, unchanged activation precision,
32CPUthreads and balanced power. Same kernel+marker instrumentation as baseline;
no added API trace or payload readbacks. Changes are aligned CONCAT, direct
scorer/top-k input, direct owned HC-collapse output and native BIG packet
prefetch. Generic CPY and FP32 HC Lt are excluded.

Live artifacts and orchestration:
`/home/llm-server/ds41-benchmarks/prefill1000/four128k-prefetch-copies-marker-profile-v1`.
After terminal success, analysis compares the ring-span466TPS profile with this
run and reconciles stage/kernel unions. Startup and prefill must not be conflated.
No notification is sent until the overall1000TPS objective is verified complete.
