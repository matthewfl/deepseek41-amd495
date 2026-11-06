# Combined prefetch and copy elimination: completed

**497.182 aggregate fresh prefill TPS**,1054.520s for524288 tokens, four fresh
131072-token prompts and zero cached tokens. This is **1.066× throughput**
against466.407TPS/1124.101s, saving69.581s. The1000TPS target still requires
530.232s less wall time, or2.011× further throughput. No goal-completion
notification was sent.

Main build94621, combined maintained-stager92142, launcher8441, controller40715,
sampler29591, terminal-only analysis44750 and stage analysis14043 all exited0.
Reclassification91837 and stage rerun58902 also exited0. Authenticated native
495714 exited normally. Source bfbfe642 and executable/DSOs are hash-pinned.
Actual2048-row four-member formation, capacity401408×4, activation precision,
exact indexer, adaptive versions and balanced power are unchanged. The final
combined stager matches all179,138,344 state bytes and preserves cache, journal,
cancellation, restart and six-row-tail checks.

## Current stage ledger

|Component|Seconds|Wall fraction|Useful TFLOP/s|
|---|---:|---:|---:|
|Routed FFN including prep/combine|408.805|38.77%|11.02|
|Dense GEMMs|253.155|24.01%|15.29|
|Attention|118.981|11.28%|6.87|
|Indexer scoring|43.271|4.10%|10.71|
|Other GPU operations|182.974|17.35%|—|
|Outside GPU kernel union|47.334|4.49%|—|

GPU union1007.186s; outside-kernel time47.334s. Stage/family/phase unions close;
there is no family overlap in this captured window. Useful dots exclude codec,
normalization, softmax and padding. Physical DDR traffic is unknown.

## What changed

Outside-kernel time falls88.052→47.334s, and native FFN109.096→96.792s.
Native BIG GU falls67.563→56.229s, consistent with the separately qualified
packet-prefetch control. Compact GU193.433→182.924s and dense257.430→253.155s
also improve despite unchanged kernels; those changes cannot be uniquely
attributed to this patch. Attention118.635→118.981s is nearly unchanged;
indexer40.951→43.271s worsens. No same-binary repeat or isolated full-model
ablation establishes a causal partition of the69.581s saving.

The journal's native-route fraction26.960%→27.096% is similar but is not a census
of every FFN invocation. Different clocks/cache/adaptive selections remain
confounds. All7680 baseline groups remain ready with no demand loading/waits or
baseline reclaim/reload. Sampled process swap stays0.

The new CONCAT kernel runs14939times/5.723s. It is classified as copy work,
not unclassified arithmetic; this correction changes no total time or TPS.
GPU copy/fill29.043s includes that newly visible kernel service, compared with
26.783s before. Dispatch count increases660704→663363 while wall decreases:
previous untraced API copy service and current GPU kernels are different trace
populations. Kernel count alone is not the optimization objective.

## Memory and interpretation

Sampled optional expert-version peak is3.519GiB;
workspace physical peak11.753GiB against
17.248GiB admitted capacity; KV4.805GiB.
Startup weights remain152.130GiB including142.383GiB baseline experts. These
owners/lifetimes do not form a measured simultaneous additive peak. Engram
remains NVMe-backed. Raw bytes/scope are in memory-scope.json.

Generic CPY and FP32 HC Lt are excluded. Source-traffic proxies and conditional
target budgets are in stage-targets.json; they are not measured DDR rates or
achievable forecasts. Live/raw artifacts and frozen analysis scripts remain at
`/home/llm-server/ds41-benchmarks/prefill1000/four128k-prefetch-copies-marker-profile-v1`. The current human-readable ledger is
[docs/prefill-stage-ledger.md](../../prefill-stage-ledger.md).
