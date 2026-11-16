# Retained precision comparisons (2026-11-15)

No new GPU measurement. Four-wave SMALL prototype is deferred at commit 3e33e5ca; compile only, no numerical or speed qualification.

All artifact paths below are relative to `state/qualification/prefill-fp4-20261115/` in the shared checkout. Tiny fixture source is `tests/runtime/check_bulk_ffn_gpu.cpp`.

## Matched synthetic format scenarios

Eight experts, D=5120, H=2304, six distinct routes/token, identical input and route construction across scenarios. Scenario 0 is native FP4; scenario 1 is compact IQ2 G/U plus Q2 down; scenario 2 alternates formats. T64/T128 are TOKEN ROWS, not 64K/128K contexts. Expert q=48/96 respectively, selecting SMALL/BIG. All six routes execute, but route six has zero combine weight: the FLOPs below count scheduled six-route mathematical work; contributing five-route work is 5/6 of these values. This excludes padding overhead.

| Rows | Scheduled FLOPs | Native FP4 complete FFN | Compact complete FFN | Native / compact scheduled TF/s |
|---|---:|---:|---:|---:|
|64|27.179090 G|4.31804 ms|3.46522 ms|6.294 / 7.843|
|128|54.358180 G|5.74319 ms|4.26525 ms|9.465 / 12.744|

Times are from `ffn-counter-small.log` and `ffn-counter-large.log`, respectively. Five repeats, fixed native→compact→mixed scenario order, not precision ABBA. Native and compact preserve their intended distinct activation contracts (native FP8-rounded/BF16 edges versus compact BF16/F32 G/U); therefore this is not storage-only precision isolation or model-quality evidence. Small bank uses repeated payload aliases, not the 384-expert independent working set.

Unique encoded payload for all eight experts, one pass: native 150,405,120 B; compact 79,626,240 B. Per expert: native GU/down 12,533,760/6,266,880 B; compact GU/down 6,082,560/3,870,720 B. These are representation sizes, not measured traffic. Logical BF16 tile input requests GU/down: T64 native 141,557,760/141,557,760 B; compact 141,557,760/70,778,880 B. T128 native 283,115,520/283,115,520 B; compact 141,557,760/141,557,760 B. Metadata, tables, stores and conversions are additional; cache reuse changes downstream requests.

## Same-pass request counters

`ffn-cache-small-trace/ffn_counter_collection.csv` contains 144 records: three scenarios × six complete graph repetitions × eight projection dispatches. First 48 records native, next 48 compact, last 48 mixed. Each block includes inactive format/size dispatches. Mean summed projection request bytes per graph: native 333.080 MB; compact 146.475 MB; mixed 212.145 MB. Mean summed projection kernel durations from THAT counter pass: 3.523945 / 2.734726 / 3.225146 ms. These omit gather/conversion/combine and are not whole-FFN durations.

Active stage medians (six samples): native GU 284.236736 MB / 2.732279 ms; native down 50.552768 MB / 0.955539 ms; compact GU 69.682304 MB / 1.693520 ms; compact down 77.388544 MB / 1.040600 ms. Medians need not sum to mean graph duration. FETCH_SIZE×1024 gives bytes: installed SDK gfx11 expression sums GL2C/EA 32/64/96/128-byte requests then divides by1024. This is a downstream request metric; do not label it physical DDR bandwidth. Write bytes were not captured in this pass. No equivalent retained T128 FETCH_SIZE pass was found.

Reproduce grouping without GPU: read CSV in order, split into 48-row blocks, sum `Counter_Value*1024` and `(End_Timestamp-Start_Timestamp)` per block, divide each by6; group exact kernel names for stage medians. Metric definition: `llm-lab/builds/rocprofiler-local/opt/rocm/share/rocprofiler-sdk/derived_counters.xml`, gfx11 FETCH_SIZE.

## Representative batch-size evidence, not precision pairs

`ffn-controlled-replay-baseline-{2048,4096,8192}.log`: complete FFN 126.239 / 170.110 / 276.827 ms. Independent second family `ffn-bf16-replay-baseline-*`:126.924 /169.303 /270.287 ms. Same weighted marginal route roster, 384 independent expert owners (~13.4 GB), mixture includes IQ1 as well as IQ2/native. Reconstructed routes are not captured per-token membership. Doubling4096→8192 improves per-token rate1.229–1.253×, not2×. These are row-cohort controls, not context-length or precision controls.

## Full-model context and attribution limits

`live-demand-warm128k/result.json`: one fresh128K HTTP request,307.920655 TPS, conservative native-FP4 selection fraction50.8273%, wall434.916575 s. Not a four-stream result, not all-FP4 versus all-IQ2. No matched full-model all-IQ2/all-FP4 runs at both64K and128K are established here.

`live-demand-late64k-analysis.json`: diagnostic trace10.261165 s, routed projection kernels4.120144 s. SMALL IQ2 GU1.35004 s and Q2 down0.79430 s; BIG compact GU0.69762 s/down0.45443 s; native BIG GU0.34289 s/down0.21357 s. Traced overlapping workload is not clean TPS. Capacity grids include inactive/sentinel work; full active route census is absent. SMALL compact accounts for52.05% projection time,20.90% trace wall, but this is not a full128K time distribution.

The approximately192 TPS shortfall from307.92 to500 cannot be attributed to weight precision alone. Even applying the optimistic observed1.253× cohort gain to the entire server would yield only386 TPS; that is an intentionally generous bound, not a forecast. A defensible explanation needs actual full-run phase/cohort/format attribution; do not rescale the late64K trace or substitute tiny-bank TF/s for full-model performance.
