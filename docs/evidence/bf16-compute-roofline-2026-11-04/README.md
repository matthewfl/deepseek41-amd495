# Sustained BF16 GEMM compute reference, unchanged power policy

Existing `bench/prefill_bf16_lt.cu` and `bench/run_prefill_bf16_lt.py`, extended only with square/representative FFN selectors and an optional sustained GEMM-only mode (`DS41_BF16_ROOFLINE=1`). No backend/model changes, no new framework. This commit contains benchmark/evidence changes only; the separate grouped-MXFP8 candidate backend is NOT required.

All timed GEMMs use BF16 A/B and output, F32 accumulation, transposed-A/nontransposed-B (production row-major weight convention). `operations=2*M*N*K*groups` counts multiplication plus addition as two floating operations. Weight decoding, activation/output conversions, allocations and model loading are OUTSIDE GEMM timing. Input data is deterministic random data converted using existing MXFP8/BF16 functions, not model activations. No CPU/NPU advertised TOPS are added.

|M,N,K|meaning|rocBLAS TFLOP/s|Lt TFLOP/s|rocBLAS ms|Lt ms|
|---|---|---:|---:|---:|---:|
|2048,2048,2048|square|24.399976|18.443723|0.704094|0.931475|
|4096,4096,4096|square|19.470157|18.635822|7.058955|7.374988|
|8192,8192,8192|square|20.482681|14.890320|53.680065|73.840698|
|2304,256,5120|one decoded expert gate OR up|19.961870|15.548523|0.302567|0.388448|
|5120,256,2304|one decoded expert down|23.461136|16.293493|0.257438|0.370688|
|5120,2048,8192|dense output-B|19.638576|15.014461|8.748022|11.442215|

The existing Lt screen examines up to16heuristic candidates with three short samples and selects one; it is not exhaustive tuning. RocBLAS uses its ordinary default algorithm. Sustained comparison alternates library order over at least three windows. Each window calibrates a repeat count targeting250ms; sampling continues until each library has at least600ms total or eight windows. Every case here took three windows, with measured totals715.95–898.50ms/library. Table values are the median of per-window per-GEMM averages, not a single cold launch. Raw logs include exact operations, chosen heuristic, duration totals and candidate short samples. All six cases share one exclusiveGPUflock over compilation/run, without other heavy CPU/GPU work. Total observed sysfs polling window27.93seconds; no full model. No additional tests authorized or queued.

All outputs finite. Existing full-output rocBLAS/Lt NMSE is below3.83e-9. Sixteen FP64 sampled dots/case use the exact converted BF16 operands; output comparison is against unrounded FP64, so observed1.74e-6–3.81e-6 NMSE includes the deliberate BF16 output boundary. This is benchmark validation, not full-model quality evidence.

Read-only sysfs sampled every250ms: driver performance policy stayed `auto`; no power/clock/profile writes. Sensor-reported power ranged21.574–54.059W, clock600–2443MHz, temperature29–41C across setup AND compute (not isolated steady-GEMM ranges). Raw paths/values are in `power-clock.json`. An ACPI platform-profile label was not available through the probed class path, so this record proves unchanged driver policy, not a newly applied platform mode.

Interpretation: against the working model arithmetic estimate~29usefulTFLOP/s at1600aggregateTPS, the best observed case24.4 is~19% lower, and the larger-square20.48 rate requires~42% improvement to reach29, before codecs/routing/non-GEMM overhead. These tested library paths provide no demonstrated1600TPS arithmetic headroom. This is NOT a strict physical/global ceiling, proof every kernel/library is capped at24.4, or a whole-model throughput extrapolation. Different layouts, custom WMMA, integer paths or algorithms may differ; the current result argues for checking the arithmetic budget before pursuing percent-scale scheduling changes.

Reproduction: `run.py` records the exact existing runner invocation and six cases. Hold `~/.cache/ds41-gpu.lock` around the entire script, as performed; it snapshots current paired shared libraries and records hashes/source/build/link commands in `manifest.json`. `run.py` uses the originating private-worktree path, which now contains this benchmark extension. No production mutation is needed. Session12176 terminal0; lock release reported immediately.
