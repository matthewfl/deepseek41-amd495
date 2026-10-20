# Current state

2026-10-20. This is the authoritative status for the consolidated source.

## Implemented code now in this repository

- Native HTTP transport, scheduler, tokenization and streaming.
- Lucebox-derived DS4.1 executor and GPU kernels, including the earlier fast path.
- Compact resident expert fallback with ready-only asynchronous official FP4 upgrades.
- Expert version leases, owner-boundary publication and usage tracking.
- Actual activation sampling and CPU idle quantization/evaluation worker with
  independent-data, artifact integrity and publication gates.
- Native KV/cache management, Engram disk lookup, pinned resource owners and
  memory/workspace admission.
- Official checkpoint cataloguing/reading and quantization codecs.

These are implementation statements, not claims of integrated acceptance.

## Incomplete requirements

1. Server-owned initial quantization from an official checkpoint is not wired.
   The native safetensors converter is included, but its output is not the same
   codec mix expected by the current adaptive baseline. Do not use it as an
   automatic substitute without that integration. Startup currently requires an
   explicit prepared model and official expert source-index import.
2. Staged prefill lost the previous conservative suffix/KV-only work reduction:
   the recorded 65,553-token case schedules 2,622,120 FFN rows rather than
   1,346,344. Cleanup has not changed this algorithm or fixed its regression.
3. Current 64K throughput, full adaptive HTTP concurrency, continued-request KV
   reuse, pressure/recovery and safe shutdown still need integrated qualification.
4. No real learned replacement has passed every gate in the latest live campaign.
   Restart/revalidation/rollback and broad output quality remain incomplete.
5. MTP integration and its mixed-version/KV transaction qualification are unfinished.
6. Inherited executor code still contains unrelated model/backend machinery and
   internal environment switches. The public interface is consolidated; removing
   unused internals and simplifying the registry remain cleanup work.

The earlier preserved configuration measured 513.51–520.29 prefill TPS and
11.77–11.93 strict decode TPS after 65,553 uncached input tokens. This source was
relocated/refactored and has not been benchmarked. Those historical measurements
must not appear as current-build results.

## Cleanup verification

- Root CPU build: 20/20 registered test targets passed (about 5 seconds).
- Root AMD495 configuration: succeeded with pinned, repo-local headers and source.
- Native HTTP binary: built successfully from this repository, including linked repo-local GGML and quantization library. No sibling build artifacts were used.
- No model, GPU fixture, benchmark, server or tuning campaign was run.

Only cleanup/build/test work is authorized in this phase. Restoring algorithms,
initial quantization orchestration and new runtime features are separate work.
