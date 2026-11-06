# Four-stream 128K ring-span confirmation: completed

All four fresh131072-token requests completed normally, with524288 fresh tokens and zero cached tokens. Launcher46906, controller3408, sampler58285 and terminal-only analysis92181 all exited0; authenticated native461855 exited. Immutable runtimefc6782f0 enables the same qualified two-span path selected by engine default1b330306. Actual four-member2048 execution, capacity401408×4, activation precision, exact indexer, adaptive expert policy and balanced power mode are retained. [Stager and admission qualification](../raw-ring-stager-qualification/README.md) passed byte-exact state and unchanged bounds before this launch.

## Result and interpretation

|Metric|Prior fused64 run|Ring spans run|
|---|---:|---:|
|Aggregate fresh tokens/s|464.515|466.407|
|HTTP prefill wall seconds|1128.678|1124.101|
|GPU kernel union seconds|1035.977|1036.049|
|Outside-kernel seconds|92.701|88.052|
|Copy/fill seconds|30.382|26.783|
|Kernel dispatches|2054710|660704|

Kernel count falls1,394,006 (67.84%), confirming the actual serving path exercised the new publication. Wall improves only4.578s/1.0041× (0.41%). Copy time falls3.599s and outside-kernel time4.650s, while total GPU union is essentially unchanged (+0.072s): dense/native-FFN variation offsets part of the savings. The isolated tail graph's32× win was real, but was not a whole-server forecast. Millions of tiny graph nodes did not represent hundreds of seconds of exposed launch cost. No same-binary repeat or isolated policy-normalized ablation proves the exact causal wall saving.

The committed journal's native-route fraction changes25.775%→26.960% under unchanged adaptive policy. This is not a census of every FFN operation and cannot normalize all stage timings; it is retained as a confound rather than ignored. All7680 baseline groups remain ready, with no demand disk loads/waits/reclaim/reload. Process swap remains zero in sampled observations. Recent PSI settles to zero after startup; final memory policy can pause optional promotions without rejecting work. Capacity and allocation scopes must not be conflated with per-stage traffic.

## Current component budget

The target remains1000 aggregate TPS,524.288s. Current1124.101s requires2.144× throughput and599.813s less wall time. The following proportional target is accounting, not a forecast that every component can improve equally. Useful FLOPs exclude codec, softmax and padding. Full-run physical DDR bytes remain unknown.

|Component|Current seconds|Wall share|Useful TFLOP/s|Diagnostic target seconds|
|---|---:|---:|---:|---:|
|Routed FFN including prep/combine|437.061|38.88%|10.31|203.848|
|Dense GEMMs|257.430|22.90%|15.03|120.067|
|Attention|118.635|10.55%|6.89|55.332|
|Indexer scoring|40.951|3.64%|11.32|19.100|
|Other GPU operations|181.972|16.19%|—|84.873|
|Outside GPU kernel union|88.052|7.83%|—|41.068|

## Next decision

Do not tune another ring-copy parameter or infer global GPU idle from outside-kernel time. The next bounded measurements have now completed: [current integrated fused64 ATT](../current-production-fused64-att/README.md) identifies a duplicate selected-ID lookup/premature payload drain; the [minimal hoist](../fused64-id-hoist/README.md) passed exact numerical/resource gates but20.228→20.240ms gives no reliable whole-operation gain, so it remains unintegrated. [GCEA cache-domain calibration](../gcea-cache-request-domain/README.md) shows785–807GB/s cached request rates versus243.7GB/s large-footprint and rules out calling those requests independently measured physical DDR bytes. The FFN ring family is closed by [complete-operation and ATT evidence](../iq2-single-projection-att/README.md); [route-fragment accounting](../route-issued-work-gate/README.md) finds only5.25% issued-dot waste in its selected histograms, insufficient to explain the throughput gap. Keep the full1000TPS objective open; no measured credible2.144× implementation has yet been established.

Live/raw artifacts remain at `/home/llm-server/ds41-benchmarks/prefill1000/four128k-ring-spans-marker-profile-v1`. Committed primary/band analyses, comparison, build/snapshot/launch receipts, process limits and stage targets accompany this report. Source-proxy bytes in stage-targets are not physical DDR. Compare summed bytes and matching summed durations, never sum rates.
