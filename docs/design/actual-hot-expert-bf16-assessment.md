# Actual hot-expert transient BF16 assessment

Source-only; no new implementation, build or GPU test. Defer this control: current evidence does not establish a credible2x component gain, and the optimistic whole-routed benefit is small before expansion costs.

The prior [exact BF16 control](../evidence/iq2-bf16-gu-control/README.md) tested8synthetic experts withQ128 andQ341–342. At the latter, compact GU7.054ms versus predecoded BF16 GU9.101ms even excluding expansion; decode+BF16 GU26.410ms. Its simple expansion17.43ms is not an optimized lower bound, but existing BF16 MMB lost without that cost. This does not cover the [actual layer8 roster](../evidence/actual-prefill-roster/actual-layer8-position2048.json), whose hottest counts are2778/2413/2348. No same-actual-hot experiment was found.

For D5120/I2304, each expert gate+up is6,082,560encoded IQ2 bytes versus47,185,920exact decoded BF16 bytes. Each original BN128 Ndescriptor revisits that expert's weights. Actual-roster totals below are logical encoded/expanded coverage, **not measured DDR transactions**:

|Q threshold|Experts|Routes (%of49152)|BN128 Ntiles|Useful GU TFLOP|BF16 expansion writes|BF16 Ntile reads|Compact Ntile coverage|
|---|---:|---:|---:|---:|---:|---:|---:|
|>=2048|3|7539(15.34%)|60|0.3557|0.142GB|2.831GB|0.365GB|
|>=1024|9|14412(29.32%)|117|0.6800|0.425GB|5.521GB|0.712GB|
|>=512|21|22915(46.62%)|190|1.0813|0.991GB|8.965GB|1.156GB|
|>=256|48|32304(65.72%)|281|1.5243|2.265GB|13.259GB|1.709GB|

Materialization eliminates repeated codec work but increases payload size7.76x. Expanded writes, read traffic, route gathering and kernel dispatch are not free, and cache reuse may reduce actual reads in either algorithm. The earlier PRELOADED25.8TF/s and raw43TF/s controls are different workloads/resources and cannot be subtracted as a codec-time budget.

If revisited, one bounded discriminator would use the actual top9experts, sequentially reusing one47,185,920B BF16 gate/up owner. Maximum actualQ2778 needs28,446,720B gathered BF16 input and51,204,096B for two F32 gate/up outputs:126,836,736B explicit additional owners, plus library scratch/handles and existing routed FFN owners. No all48expert or persistent multilayer cache is needed for this diagnostic. All other experts stay on the original compact path, with no duplicate output ownership. The existing13GiB bank cap is **not free headroom**: production would need a complete phase-coexistence/retirement and fallback-union allocation proof, not a nominal-buffer fit assertion.

A rocBLAS path must preserve BF16 input and F32 accumulation **and F32 gate/up outputs before** the existing DS4 clamp/SwiGLU→BF16 hidden edge. BF16 GEMM outputs before activation would introduce additional rounding. Library accumulation order may differ despite unchanged precision, requiring explicit numerical qualification; an existing BF16 MMB reference can preserve original K order but is already negative atQ341. Expansion must reproduce canonical dequantization→BF16 exactly. Baseline GGUF weights are not authenticated captured versions, so any fixture must retain that label.

The actual baseline GU median147.692ms and routed GU+down+combine242.963ms are from [the same roster control](../evidence/actual-compact-ffn/README.md). For top9's0.680TF, previously measured20–24TF/s library rates imply28–34ms of matrix work alone. Allocating29.32% of147.7ms proportionally to useful dots gives a43ms **proxy**, suggesting at most roughly9–15ms improvement before expansion/gather/output costs (~4–6%of243ms). This is not a strict bound: expert service cost is not necessarily proportional to useful dots, and those library rates were measured on other shapes/output policies. A filtered compact baseline and the exact F32-output library shape would have to be measured. No35TF engine or2x GU gain has been demonstrated here.

Given these limits, another single-expert/cache microcontrol is deferred behind correctness and larger pipeline/architecture work. This finding does not prove lossless predecode fundamentally impossible; it rejects treating it as an evidence-backed large system gain now.
