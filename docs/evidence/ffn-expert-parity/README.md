# Complete FFN expert parity control

Private ordinary asynchronous control, same DSO and immutable helpers/weights/workspace, compares canonical serial (0), partition serial (1), and two-group overlap (2). No production source changed. GU even BIG+SMALL records readiness; child executes even compact down while main executes odd GU; main joins child before all native work, odd down, native down, and combine. Fixture-owned stream/events precede execution and child drains before owners retire. No attention or second backend.

One device compile succeeded; initial host compile failed only for missing ggml-ds41-bulk.h include. Host-only repair reused the identical compiled HIP object/DSO. Original build.log and host-repair-build.log retained. Both private APIs are dynamically exported. Fresh metadata: big GU 253 VGPR/46 SGPR/55296 LDS; big down169/48/36864; small GU114/36/27648; small down107/40/27648. All wave32, private0, spills0. Necessary resource fit does not establish simultaneous placement.

GDB exited normally (inferior557626, status0). Canonical reference full output/shared/normalized/routes/journals/completions, scratch routing IDs/bounds/descriptors, and full poisoned hidden+routed matched modes1/2/0 exactly. Full input and mixed compact/native weights stayed unchanged; owners refunded. Routes:9425 native of49152. No native_hidden comparison was made.

Six symmetric timing windows, each four whole FFN calls and over1s, produced mean GPU times280.255890ms canonical,286.931118ms partition serial,288.000134ms overlap. Thus overlap is2.76% slower than canonical and0.37% slower than partition serial in this fixture. Validation copies and input poison are outside timing; per-call journal reset precedes the start event equally for all modes. All compute/conversion/descriptor/partition/event/join/combine costs lie inside. This result does not distinguish failed concurrent placement from interference; the bounded follow-up below distinguishes dispatch overlap. No clock telemetry, cold/capture serving claim, or TPS forecast.

Artifacts: ~/.cache/ds41-runs/ffn-expert-parity-v1, including exact commands, host/source hashes, frozen runtime/archive pins and hashes of every imported HIP link object. Frozen graph ABI source is bfbfe642; non-MMB HIP objects are explicitly recorded current-build inputs, so this is a private comparative DSO, not the exact frozen serving DSO.

## Same-binary kernel trace

One qualified rocprofv3 7.14 kernel/HIP/memcpy trace of the unchanged binary/DSO returned0 with full numerical and ownership PASS. Stream IDs1(main) and3(child) were used, not hardware queue IDs. Analyzer reconstructs25 complete input→combine bulk packets, verifies exact compact GU/down/native signatures and native join ordering, and closes invocation order: numerical gates0,1,2,0; warmups0,1,2; then six timing windows0,1,2,2,1,0 with three calls each. Total mode counts9/8/8. No packet overlaps another.

The six timed overlap packets show62.943–71.238ms intersection of odd GU and even down. Even down is entirely inside odd GU at dispatch scope. Median oddGU/evenDown union115.467ms, intersection65.333ms; partition-serial union116.914ms. Thus dispatch overlap occurs, while kernel elongation nearly consumes the removed serial interval. This does not prove individual CTA co-residency.

| Window mode | GU odd BIG/SMALL ms | Down even BIG/SMALL ms | Native sum ms | Shared GEMM sum ms |
|---|---:|---:|---:|---:|
| 1 serial |72.688/7.736|39.534/4.799|61.922|28.557|
| 2 overlap |107.892/7.254|58.188/5.897|58.343|27.834|
| 3 overlap |111.302/7.426|60.268/7.403|59.525|28.194|
| 4 serial |66.864/7.240|36.719/4.589|58.786|27.709|

Over all six timed packets per mode, median GUodd74.930→115.467ms (+54.1%) and DownEven42.067→65.333ms (+55.3%). Both BIG kernels elongate strongly; odd SMALL GU remains close to its serial controls, and even SMALL down also grows. Nonoverlapped even GU73.829 vs74.529ms and odd down40.489 vs40.901ms medians stay close. Native and shared work remain source-identical; their measured variation shows drift, so these are bounded directional observations, not exact causal cycle accounting. Shared control consists of the final three GEMMs after four router GEMMs, verified seven GEMMs per timed pre-bulk region.

Partition-serial total GU/down durations do not establish a large skipped-CTA penalty: first partition window157.680/86.958ms vs preceding canonical153.060/86.687ms, second147.234/81.926ms vs following canonical151.552/83.848ms; direction changes with drift. The unprofiled complete operation is the performance decision: no gain. Profiled event/wall times are not compared against unprofiled. No ATT, extra candidate, tuning, or serving integration follows.

Reproduce offline: `python3 bench/analyze_ffn_expert_parity_trace.py ~/.cache/ds41-runs/ffn-expert-parity-v1/trace`. Retained raw CSVs/driver log and emitted analysis/Perfetto use nanosecond timestamps converted to microseconds only for Perfetto. Canonical `GUodd`/`DownOdd` fields in analyzer output mean its unsplit full group; parity naming applies only modes1/2.
