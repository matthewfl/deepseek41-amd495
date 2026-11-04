# Shared-arena synchronized prefill: actual short profile

Four fresh16,384-token prompts, zero cached tokens, **173.379609 seconds** shared
request-start-to-last-first-token wall time: **377.991394 aggregate TPS**.
This is instrumented16K evidence, not128K qualification or an unprofiled win.
The previous unprofiled same-build-family/no-shared-arena result was349.237TPS;
SDK overhead and asynchronous expert promotion prevent causal attribution of
that difference to this change alone.

| Component | Kernel seconds | Share of request wall |
|---|---:|---:|
| Expert FFN, including packing/combine |64.576|37.25%|
| Dense GEMM, including unattributed shared/Engram/indexer projections |36.649|21.14%|
| Attention |25.865|14.92%|
| Other kernels |24.716|14.26%|
| Wall outside kernel intervals |21.574|12.44%|

297,141 kernel records; kernel interval union151.805859seconds (87.56% of
request wall). Kernel interval coverage is not hardware utilization. DMA
was not traced separately and can occupy some of the uncovered interval.
Source names alone do not resolve every dense GEMM to a model projection.

HIP allocation/free/registration API interval union was0.993377seconds;
only0.634003seconds of it was outside kernel intervals. These are temporal
bounds, not causal attribution. Allocator churn is now too small to explain
the remaining4.23x throughput gap at16K. Even eliminating ALLexpert FFN time
would leave108.804seconds (~602TPS); optimizing FFN alone cannot reach1600.
Dense projections, attention, miscellaneous work and dispatch must also improve.

The target allows40.96seconds for65,536 input tokens. Context growth changes
exact indexer work, so this short profile cannot establish128K scaling. The
next baseline measures a single fresh128K prompt and matched64K using the same
current four-slot configuration; relative concurrent efficiency is T4/(4*S1),
with desired efficiency>=0.60 and the absolute1600TPS target retained.

Capacity401408/four slots and balanced power mode stayed unchanged. Full resident
baseline admitted successfully; final swap and expert demand-I/O waits were zero.
MTP was omitted for this prefill-only run. Active mixed precision policy remained
enabled; final hot overlays were2.557GB/136versions, and committed route counters
reported14.66% native observations. Separate runs need not have identical resident
expert precision mixes. The pre-authority-fix512 profile's native counters are
not comparable to these corrected counters.

Raw traces remain in the machine-local directory in raw-location.json. Snapshot
hashes, actual summaries, classification script and allocation analysis are retained
here. SDK versus client clock alignment assumesCLOCK_MONOTONIC without an independent
calibration; this limitation applies to interval clipping and overlap attribution.
