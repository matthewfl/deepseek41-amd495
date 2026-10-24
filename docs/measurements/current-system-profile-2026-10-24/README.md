# Selected system-profile audit: observer forces eager execution

Run decode17-b2-current-system-profile-v1 completed functionality/GDB0, instrumented and headline ineligible. Four binary/library hashes match before any rebuild. Fresh20 SDK timestamp brackets uniquely establish CLOCK_MONOTONIC. Selected88 decode scopes comprise60 first-response and28 follow-up rounds; warmup/prefill are intentionally untraced. Rates are diagnostic, not qualification.

Critical limitation: system ROCTX enables the per-node ggml observer. Backend begin rejects replay when ggml_cuda_trace.installed (ggml-cuda.cu~8300), yielding **zero captures/replays,113 host_diagnostic_capture fallbacks**. No HIP graph API appears. Therefore this trace cannot establish normal MTP eager versus target replay overhead. Target and draft are both eager here. PAGED_MAP/CACHE timing labels alone are not the replay-blocker explanation.

| Native window | Wall ms/round | GPU union | GPU-uncovered |
|---|---:|---:|---:|
| First response after fresh64K prefill |145.545|116.038|29.507|
| KV-reusing follow-up |145.661|117.800|27.861|

These are clipped native CLOCK_MONOTONIC envelopes. GPU-uncovered time is not removable CPU time. HIP API summed durations overlap GPU execution, other API calls and threads; never add them as a critical-path budget. StreamSynchronize averages93 calls/round and85.967/88.544ms summed duration, only12.470/12.760ms of summed intersections lies outside GPU union. LaunchKernel3904/3988 calls/round costs18.680/18.552ms summed, with2.611/2.412ms intersecting GPU-uncovered regions. MemcpyAsync902/931 calls cost6.267/6.501ms sum,3.174/3.241ms outside GPU union. Observer/SDK overhead changes dispatch behavior and timing.

Source-family kernel sums ms/round (first/follow-up): other linear43.964/44.164; adaptive FFN34.664/36.365; attention7.546/7.400; routing/indexing6.737/6.773; elementwise5.175/5.161; copy/fill3.522/3.560; quantization.576/.609; unknown13.854/13.769. Families are source-name attribution, not target/draft partition, and sums differ from busy unions.

Exact target-gathered marker windows total131.971/131.813ms per round; their kernels sum107.591/109.344ms. Outside those markers kernels sum8.447/8.457ms, including MTP and other rollback/host work; it is not a pure MTP label. Target-window LaunchKernel counts3436/3521 per round; outside467/467. No graphLaunch exists. Explicit HC kernels: pre1.0496/1.0487, post.5129/.5061, collapse.3038/.3002ms, total1.8663/1.8550. Generic HC projection/RMS operations remain in generic linear/elementwise families; do not call explicit kernels the entire HC subsystem budget.

## Corrected replay-compatible system smoke

An isolated one-TU overlay of the maintained eager replay fixture, using current backend libraries read-only, wraps main in direct ROCTX Resume/Pause. System SDK selected regions with LUCE_DS4_ROCTX=0 passes:54 captures111 replays,165 hipGraphLaunch records,54 instantiations and363697 kernel records. All maintained numerical/lifetime cases pass. Thus SDK system API tracing supports replay when the per-node observer is disabled; direct selected-region controls are independent. Main payloads were unchanged. Artifacts remain in ~/.cache/ds41-runs/system-replay-smoke17 including exact build/launch commands and source wrapper. No new full model was run for this smoke.

A new observer-disabled diagnostic is required before attributing normal replay host overhead. No optimization or TPS claim follows from this eager-only profile. Derived analysis scripts and results preserve original records unchanged.
