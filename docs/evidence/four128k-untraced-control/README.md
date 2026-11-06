# Same-binary four-stream128K without tracing

The completed control measures **571.497 aggregate fresh tokens/s**,
**917.393s** for524288tokens. The target1000TPS/524.288s is not achieved:
**1.750x** further throughput, or
**393.105s** less wall time, remains necessary.

|Observation|Kernel/marker tracing|Without tracing|
|---|---:|---:|
|Aggregate fresh TPS|497.182|571.497|
|Prefill wall seconds|1054.520|917.393|
|Sampled process CPU core equivalents|5.650|0.945|
|Median sampled GPU clock GHz|1.5225|1.932|
|Median reported power W|53.9855|53.896|
|Median reported GPU busy percent|99|97|
|Sampled process swap bytes|0|0|
|Baseline-expert demand waits|0|0|
|Journal native-format fraction|27.096%|27.954%|

The comparison is **1.14947x throughput /137.126s shorter wall**. This is a
measurement correction, not a kernel optimization. Sparse clock/power/busy
samples are not active-cycle integrals or proof of a causal power mechanism.
Power mode remained balanced; no device-control settings were changed.

## Scope and verification

Both runs use immutable bfbfe642, capacity401408 across4streams,2048memberrows,
exact indexer, MTPoff and identical adaptive policy. All5executable/shared-library
hashes and all4complete request-message hashes match. Configuration bytes match.
Each request contains131072fresh tokens and zero cached prefix; actual
formation/preflight prove four2048-row members and no ordinary512fallback.
The untraced native-runtime receipt has no ROCP/LD_PRELOAD settings and no
loaded tracing SDK (the ordinary ROCm registration library remains).

Launcher52104, controller45079, sampler28466 and analysis95474 exited0.
Native513146 exited and was verified absent. All7680baselinegroups remained
resident with no demand loads/waits/reclaim/reload. The final journal observation
count is identical63,654,882; native selections differ by0.86percentage points,
and optional expert allocations differ. Adaptive/cache state and clocks are not
normalized by this single noninterleaved comparison. Do not assign all137seconds
causally to one profiler function or use the clock ratio to normalize kernels.

The [saved CPU profile](../profiler-cpu-attribution/README.md) motivated this
control: profiler queue-interposition workers account for462.65 of816.04sampled
CPU-seconds in the earlier16K experiment. Its CPU share is not removable critical
path wall time.

## What remains unmeasured

There is no per-kernel trace in the new run. The old component seconds, traffic
proxies and stage TFLOP/s describe the traced497TPS run; **they cannot be rescaled
and presented as new measurements**. Lightweight owner-thread phase counters
have now been implemented in source and CPU-tested, with runtime/stager
qualification pending. They use existing synchronization points and no SDK
per-kernel callbacks. This is the next macro-level profiling tool.

Full artifacts are at `/home/llm-server/ds41-benchmarks/prefill1000/four128k-unprofiled-frozen-v1`.
Reproduce analysis with `bench/analyze_untraced_prefill_control.py --reference
<four128k-prefetch-copies-marker-profile-v1> --untraced <this-run> --output
<comparison.json>`. The analyzer validates terminal receipts, scopes, hashes,
request equality, formation/fallback, telemetry and journal observations.
