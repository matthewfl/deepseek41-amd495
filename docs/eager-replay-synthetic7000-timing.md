# Bounded 7000-node replay timing

The optional timing fixture completed normally under the shared GPU flock using source1c7c078, current native libraries, no model load, and no root build changes. All maintained assertions passed, including q1–5, actual compact/native device-roster transitions with bitexact journals, and two7000-node owners under11895456B occupied pinned metadata. Final counters were34captures/98replays, with only the two deliberately tested fallbacks. [Raw output](evidence/eager-replay-synthetic7000-timing.log) and [binary provenance](evidence/eager-replay-synthetic7000-timing.json) are preserved.

Eight steady iterations per mode followed three untimed warmups. Events were allocated once; each iteration explicitly submits asynchronously and then fences while retaining the proof. Inputs and graph owners remained allocated. Median milliseconds:

| Mode | Begin scope | Host async submission | Full synchronized wall | Stream event span |
|---|---:|---:|---:|---:|
| Eager | .000020 | 7.140485 | 13.852010 | 13.832861 |
| Replay | .000200 | 1.352511 | 14.831710 | 14.824731 |

Replay reduced host submission by5.788ms; synchronized wall did not improve in this screen. This is an eager-then-replay sequence without randomized orders, so it does not isolate clock/power drift or establish an intrinsic7% GPU regression. Stream event spans include host feeding gaps between their markers, rather than a sum of device kernel execution. The begin scope only arms the request: signature encoding/admission occurs inside graph_compute_async and is included in host submission. It was **not separately timed**. The result supports reduced CPU launch overhead, not an inference that HIP graphs necessarily reduce device runtime or increase model throughput.

This synthetic SCALE chain is not a model TPS predictor. The actual normal v2 qualification independently achieved86replays without fallback but13.9167/12.4819 cold/continued TPS, with512.739 prefill TPS. High hit rate alone therefore does not establish the remaining throughput gain.

## Remaining FFN library scope

Installed rocBLAS/hipBLASLt APIs do not accept GGML IQ2_XXS/Q2_K block structures or their per-block codebooks/scales directly. They cannot replace the dominant compact route kernels by dispatch alone. Full dequantization changes the traffic/storage problem; dequantizing to F16/BF16 also rounds some original block-scale products and requires a separate precision/quality proof. Preserving normalized code values and applying block scales after tensor operations requires a custom kernel, not reuse of a ready library GEMM. At q1–5, mostly single-token experts also leave the tensor-core column dimension underfilled. Existing tiny-M native WMMA and the repaired normalized-F16 dot2 full pipelines already failed to improve mixed FFN.

The prior model-free identical-payload screen measured q3compact .998ms actual versus .855ms checksum-load, about1.17x headroom on that kernel/geometry; actual route captures showed only14.99% maximum compact weight payload reuse. These do not prove an immutable hardware floor, but they provide no credible1.5x whole-FFN library substitution. Reopening a library path requires a concrete supported codec/layout or demonstrated larger batching geometry; another small tile/bit sweep is not justified by this evidence. A material change in native-hot share would warrant fresh mixed-codec profiling, since the previous~6% route share limits gains confined to native kernels.
