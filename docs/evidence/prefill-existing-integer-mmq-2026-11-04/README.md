# Reject existing integer MMQ at8192-token bulk prefill

One existing production resource-admitted integer-MMQ candidate, no geometry sweep or production changes. E384,D5120,H2304,six distinct routes/token,Q8192; independently owned deterministic compact IQ2_XXS gate/up and Q2_K down payloads (3,822,059,520 bytes). Same weights, F32 input and routing in both paths. Uniform has128 routes/expert; common-hot skew has56–342. These are component/pipeline synthetic measurements, not serving throughput or checkpoint quality.

Baseline calls actual exported `ggml_cuda_op_ds41_bulk_ffn`, including conversion, grouping, fused GU/activation, down and combine. Candidate reuses existing expert-pointer MMQ, grouping, input Q8_1, separate gate/up, existing SwiGLU, hidden Q8_1, Q2_K down, combine. Shared contribution is zero in both; input is already contiguous, so no external per-stream packing/scatter. Median5 HIP-event samples after one warmup, one exclusive sharedGPU flock covering compilation/run. No HIP graph capture: both baselines use their actual enqueue paths. Component medians need not sum to whole-pipeline medians.

|routing|BF16 bulk ms|integer MMQ ms|baseline/candidate|
|---|---:|---:|---:|
|uniform|231.338120|289.097351|0.800x|
|common hot skew|272.750946|374.183777|0.729x|

|candidate component ms|uniform|hot skew|
|---|---:|---:|
|grouping|2.183|2.077|
|input Q8|4.437|5.013|
|gate|65.671|92.100|
|up|63.533|100.193|
|activation|5.584|5.581|
|hidden Q8|3.245|3.532|
|down|139.647|167.785|
|combine|5.732|5.725|

Full output finite comparison versus BF16: uniform NMSE0.000189820102,maxabs0.0267353076,maxabs/maxref0.0151036552; skew NMSE0.000190566784,maxabs0.0211000293,maxabs/maxref0.0139039843. This changes activation precision (BF16 to Q8_1 at input/hidden), weight-rounding/scale association and accumulation; it is not an exact replacement. No independent FP64 oracle/full-model quality claim. Format4 native is excluded and its served policy would require disjoint native fallback; no mixed-policy integration follows from this screen.

An initial direct fixed128 template launch failed, not a valid performance result: IQ2x128 uses57,856 bytesLDS but Q2x12870,144 exceeds65,536 device limit (mmq_y128). Valid comparison calls existing `mul_mat_q_case` production resource selector, which filters unsupported tiles; no autotune sweep. Rejected initial log retained. The source filename retains128 as historical diagnostic name, not a promise every projection uses128.

Why integer peak is insufficient: `mmb-w8a8.cuh` has two integer WMMA perK32 plus eight int-to-float conversions/scaled FP32 accumulations per16x16 fragment. Current BF16 also has two WMMA perK32; no automatic instruction-count halving. IQ2 scalesK32; Q2 affine scales/minimaK16 require correction. Existing MMQ already implements these codecs, so another plain integer-WMMA port is not an untested major opportunity. This8192 result closes the small-batch MMQ16 padding coverage gap.

Reproduce (exclusiveGPU lock; no model/server):

```sh
flock -w 240 ~/.cache/ds41-gpu.lock sh -c 'python3 tests/runtime/build_prefill_expert_mmq128.py --build /home/llm-server/ds41-adaptive-runtime/build/server --output /home/llm-server/.cache/ds41-runs/prefill-mmq128 && timeout 120s /home/llm-server/.cache/ds41-runs/prefill-mmq128/prefill-expert-mmq128'
```

Source after run only corrects printf size_t formats and labels; numerical/dispatch code unchanged. Compile log retains original harmless formatting warnings. Raw logs/hashes are adjacent.
