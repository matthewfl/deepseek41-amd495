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
2. The experimental adaptive prefill stager does not perform the earlier
   suffix/KV-only work reduction: its recorded 65,553-token case schedules
   2,622,120 FFN rows rather than 1,346,344. This is not a measurement of the
   default launcher path, whose model/layout gates need separate verification.
3. Current 64K throughput, full adaptive HTTP concurrency, continued-request KV
   reuse, pressure/recovery and safe shutdown still need integrated qualification.
4. No real learned replacement has passed every gate in the latest live campaign.
   Restart/revalidation/rollback and broad output quality remain incomplete.
5. MTP integration and its mixed-version/KV transaction qualification are unfinished.
6. Shared graph/scoring helpers and internal environment switches remain where
   the current native implementation still references them; alternate serving
   backend and launch implementations were removed. Public launch profiles, multi-model routing and unrelated factory
   backends have been removed. The registry implementation is separated into worker, policy, publication,
   memory, quality, maintenance and lifecycle files.

The earlier preserved configuration measured 513.51–520.29 prefill TPS and
11.77–11.93 strict decode TPS after 65,553 uncached input tokens. This source was
relocated/refactored and has not been benchmarked. Those historical measurements
must not appear as current-build results.

## Cleanup verification

- Root CPU build: 18/18 current CPU test targets passed after removing two retired reference-cache/codec targets. Native CLI/config checks also pass without loading a model, including the
  native hot-tier admission limit and rejection of obsolete options.
- Root AMD495 configuration: succeeded with pinned, repo-local headers and source.
- Native HTTP binary: built successfully from this repository, including linked repo-local GGML and quantization library. No sibling build artifacts were used.
- All 14 optional GPU fixtures and the retained operator benchmark built successfully. The server and GPU fixtures also rebuilt successfully after formatting. They were not executed.
- Isolated source-only archive: native configuration and a clean CPU build plus all 18 CPU targets pass outside this checkout; no old project paths appear in the native cache.
- Old DS4.1 native worktrees in home were archived and removed; this is the only active home project.
- Fresh-cache configuration reproduces the same native/GPU arithmetic flags and compiler definitions as the verified configuration; the fixed build refactor introduced no differences in those settings.
- No model, GPU fixture, benchmark, HTTP service or tuning campaign was run.

Implementation toward docs/design.md is now authorized. Work proceeds decode-first,
with isolated worktrees for checkpoint preparation, memory adaptation and serving
reliability. Current-build end-to-end measurements remain necessary; historical
results do not establish the performance target.
