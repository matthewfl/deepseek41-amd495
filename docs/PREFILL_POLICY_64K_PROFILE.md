# Current 64K prefill profile: kernel work dominates

The frozen policy engine completed a fresh65,553-token prefill under full
ROCTX/HIP/kernel/copy tracing in152.249s (430.565TPS, diagnostic only). The
unprofiled live result was147.038s/445.824TPS; retain that as the throughput
comparison. This request generated one output token, so its reported first-token
“decode TPS” is meaningless: **no steady-state decode steps were executed**.
The separately measured live511-step decode pass remains the decode evidence.
No performance changes were made during this capture.

The GPU ran kernels for148.822s, or97.75% of the152.249s enclosing ROCTX prefill
range. Kernel+copy union is149.097s. Internal intervals without a kernel total
3.402s; their largest261ms gap occurs near startup. Even eliminating every
such gap cannot supply the roughly16s reduction from the unprofiled147.038s
result to the500TPS target (65,553/500=131.106s). Prioritize substantial kernel
throughput/traffic changes rather than small launch-count reductions.

## Actual kernel time

Times sum device durations. In this capture the kernel union equals the sum,
so the captured GPU kernels do not overlap. Kernel families are symbol-based,
not guesses from coarse host phase timers; they do not partition whole model
phases perfectly (dense projections can belong to attention or FFN).

| Family | GPU seconds | Launches |
|---|---:|---:|
| IQ2_XXS routed MMQ, gate/up |37.156|440|
| Flash attention, all variants |25.874|220|
| Q2_K routed MMB down, both tile sizes |23.760|322|
| Q8_0 MMQ |13.000|692|
| Q8 dense MMB |11.259|1,075|
| Vendor GEMMs, multiple types |7.411|536|
| HC and selected normalization |6.367|2,068|
| Device copy kernels |6.079|29,767|
| Attention indexer/top-k |4.255|216|
| Activation quantization |3.152|971|
| Q2_K MMQ down, short tails |1.965|59|
| GLU |1.220|440|
| Routing sort/task metadata |1.140|601|
| Combine |0.948|220|
| Other kernels and fills |5.234|34,018|

The measured scoped MMB flag is active: large-band Q2_K down uses **both**
BN128 and BN64 kernels. BN128 totals14.875s/161, with median92.395ms and
p9599.181ms; BN64 totals8.884s/161, median55.382ms and p9564.050ms.
Their typical combined~148ms exceeds the uniform-route component fixture's
~131ms. This is evidence that real work differs, not proof of route imbalance:
actual expert counts were not collected. The IQ2 MMQ kernel median is106.506ms,
p95115.630ms, max134.636ms. The previous exact sign-permutation change was
already tested and did not help; the generic MMB IQ2 path was slower. Do not
repeat those negative gates.

The dominant streaming-attention instantiation is
`ds4_flash_attn_d512_streaming_wmma_kernel<2,true,true,16>`:24.468s/145,
median167.723ms, p95175.070ms, max377.219ms. Its common workgroup is32×16×1
and recorded global grid262144×32×1. ROCprof grids are recorded global work-item
dimensions; they are not direct matrix input dimensions. The complete summary
retains dimensions/counts for every kernel, including IQ2 and both MMB tiles.

There are5,800 `hipStreamSynchronize` calls whose host durations total148.556s.
They primarily wait for already-counted GPU work; adding that to GPU time would
double count. All HIP kernel-launch host calls together total0.427s. Numerous
short copy kernels deserve attribution, but deleting their6.079s alone is also
insufficient and some copies are required for tensor layout/data movement.

## Layers, query bands and attribution

Every kernel record matched a HIP API correlation ID. HIP API timestamp and
thread identify its enclosing ROCTX leaf range, so asynchronous work is attributed
to the host operation that submitted it, **not** to whichever host scope happens
to overlap GPU execution. There are228 marker ranges,71,645 prefill kernels,
and only one prefill kernel outside a leaf layer range. The compact CSV supplies
all228leaf bands × observed operation families, with count, total,p50,p95,max.

| Layer | Recorded query bands | Total GPU seconds | Selected observations |
|---|---|---:|---|
|0|8×8192 +17|5.858|IQ2=1.777s, downMMB=1.205s, flash=.406s|
|1|8×8192 +17|7.523|Engram/vendor GEMM work differs from layer0|
|2|8×8192 +17|8.792|flash1.368s, index/top-k1.134s|
|8|8×8192 +17|8.484|flash1.355s, index/top-k1.136s|
|14|8×8192 +17|9.967|vendor1.877s, flash1.298s, index/top-k1.077s|
|19|8×8192 +17|6.722|IQ2=1.782s, downMMB=1.194s, flash1.347s|
|24|2176 +17|.527|Shortened causal-decoder tail|
|36|640 +17|.240|Shortened causal-decoder tail|
|39|256 +17|.160|Shortened causal-decoder tail|

Layers20..39 do not all execute65,553 fresh queries. Layer20's earlier bands
mostly build required KV state; the final full band contains much more work.
The causal tail shrinks further in later layers. Compare equal query bands and
actual source/cache roles, not layer totals as though each layer did equal work.
The trace contains actual64K request execution, but **kernel argument values
such as exact K/V strides and candidate lengths are not recorded**. Query counts
come directly from ROCTX; exact attention tensor shapes require source-level
reconstruction or a bounded explicit shape diagnostic. Do not invent them from
the grid alone.

## Budget and next bounded diagnostics

The current unprofiled target needs~15.93s saved. As an illustrative budget only,
a30% cut in37.156s IQ2 work plus20% in23.760s downMMB work saves15.90s.
The traced run itself needs21.14s removed;40% IQ2 plus25% flash would save21.33s.
These are requirements, **not predictions**. Improvements must be demonstrated
with complete operators, then one admitted fresh model run. The existing grouped
hipBLASLt capability gate exposes zero BF16 grouped algorithms for either tested
output type on this installed interface, so it is not a ready replacement.

The next route-distribution diagnostic should reuse MMID's already-produced
`expert_bounds[0..384]` on a sampled full8192query band. Allocate a bounded pinned
buffer once, queue D2H on the inference stream after sort completion (or a copy
stream with an explicit event), and process it only after its completion event.
Copy385int32 values=1,540bytes per sampled projection. Record layer,band/query
count,projection,expert count,active count,p50/p95/max routes,top1/top8share,
max/mean and64/128tile padding. For MMB also record actual large/small task counts
and padded sentinel slots; do not infer them from maximum grid capacity. Initially
sample layer2 and14, bands0and7, gate/up/down separately, at most12samples. No
per-layer synchronous readback or host route selection in the production path.
An asynchronous completed histogram may seed a small deterministic skewed fixture
that reproduces actual bounds and verifies complete outputs before optimization.
Do not run the model again solely for this until the owners identify the question
it resolves; current kernel/shape data already supports substantive investigations.

Dense Q8 projections account for another24.259s and merit a separate source/shape
review. Any dequant-to-vendor proposal must include dequantization, scratch,
gather/scatter and F32/BF16 boundary changes, preserve storage precision and host
reserve, and not hide one-time setup or silently change checkpoint quality.

## Safety, provenance and reproduction

Binary: `/home/llm-server/ds41-lucebox-decode/adaptive/build-policy-a82a6164f9/luce_server`.
Profile bootstrap-adaptive, native hot cap256MiB, MMB enabled, context73728,
chunk8192, direct/noGDB. Frozen source prompt SHA256 and model header SHA256,
model size, binary/library/source build hashes are in the retained manifest.
Checkpoint is the experimental IQ2_XXS gate/up +Q2_K down bootstrap; no quality
approval or equivalence to the official checkpoint is implied. No checkpoint
conversion occurred. Prefix cached_tokens=0; actual prompt65553,output1.

Shared launcher flock was held for the entire server. The request finished in
152.56s wall and exited0. Guard reserve15.4GiB, minimum observed16.027GiB,
no guard signals. Server201365 was identity-checked then stopped with SIGINT;
rocprof logged all CSV outputs and finalization, exiting130 as expected. All
request/server/guard sessions were reaped before GPU release.

Artifacts:

- `records/policy-prefill64k-profile/`: manifest, server/request/guard evidence,
  authoritative result/events and compressed original CSVs (5.5MiB archive).
- `records/policy-prefill64k-roctx-summary.json`: source CSV SHA256s, full kernel,
  HIP, layer/band, dimensions and gap aggregates.
- `records/policy-prefill64k-layer-bands.csv`: compact operation-by-layer/band table.
- `tools/analyze_lucebox_prefill_trace.py`: correlation-based stdlib analyzer.
- Original uncompressed trace remains at
  `/home/llm-server/ds41-adaptive-runtime/records/policy-prefill64k-roctx/MFL-GMK/`.

To reproduce CPU analysis, extract the archive into a new directory and run:

```sh
python tools/analyze_lucebox_prefill_trace.py EXTRACTED_DIRECTORY \
  --output NEW_SUMMARY.json
```

Capture follows `docs/LUCEBOX_PREFILL_PROFILE_PROTOCOL.md` with explicit policy
binary, bootstrap-adaptive, MMB on, full frozen prompt and one output token;
`DS41_DEBUGGER=none`, `LUCE_DS4_ROCTX=1`, and rocprofv3 kernel/HIP/marker/copy CSV
flags. This full trace was explicitly authorized to establish real64K costs.
