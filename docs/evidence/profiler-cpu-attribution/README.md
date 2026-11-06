# CPU attribution exposes a profiler-overhead question

This analysis uses the already completed four-stream 16K CPU/HIP experiment,
not a new run or a 128K speedup claim. GNU gprofng reports 816.040 sampled
CPU-seconds across threads. Of these, 462.650 CPU-seconds (56.69%) are
attributed to the call-tree branch rooted in
`rocprofiler::internal_threading::TaskGroup::async`, through
`rocprofiler::hsa::queue_interposition::write_interceptor`, into HSA.
The collection interval is about 176.083 seconds, so this branch represents
roughly 2.63 CPU core equivalents during collection.

The largest exclusive entry is an unresolved HSA internal function,
766.650 CPU-seconds (93.95%). Its synthetic gprofng offset is retained in the
raw output; a nearest exported symbol from addr2line does not reliably identify
that internal function. The call tree proves attribution to profiler work,
not a precise HSA wait implementation or a removable wall-time percentage.
The experiment log confirms initial pause, resume at 334.105585243 seconds,
and pause at 510.188903175 seconds. Startup was excluded by the collector gate.

Files:

- [Function report](functions-top15.txt).
- [Call tree, first 15 entries](calltree-top15.txt).
- [Summary and limitations](summary.json).

Reproduction uses the existing experiment path in summary.json:
`gprofng display text -limit 15 -functions <experiment>` and
`gprofng display text -limit 15 -calltree <experiment>`.
These are offline reads, with no model or GPU execution.

## Decision and running control

The latest traced 128K benchmark also consumes about 5.65 CPU core equivalents
between its first and last in-window process samples. Sparse telemetry reports
about 1.52GHz GPU clock and 54W reported power. These observations do not prove
that profiler CPU work causes lower GPU clocks, or that removing tracing will
produce a particular speedup. They justify checking the measurement process
before assuming every throughput gap is a kernel defect.

A four-stream 128K run of the identical frozen bfbfe642 binary is now running
without the rocprofv3 wrapper. Artifact directory:
`/home/llm-server/ds41-benchmarks/prefill1000/four128k-unprofiled-frozen-v1`.
All five executable/library hashes match the traced run. The same configuration,
diverse fresh prompts, 2048-row members, exact indexer, adaptive policy,
GDB wrapper and balanced power mode are retained. There is no CPU profiler.
Only the tracing wrapper is intentionally removed; sparse read-only sampling
remains. Native PID 513146 was authenticated live after launch.

No new throughput result is available yet. This single noninterleaved control
will still need adaptive-route/cache/runtime-library comparisons; it cannot
establish a causal power mechanism. Without tracing, prior per-stage durations
must not be rescaled and presented as new measured component times.
