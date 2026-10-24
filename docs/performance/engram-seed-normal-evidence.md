# Exact seed-read overlap normal qualification: goal unmet

Run `decode17-q3-blocking-sharedmaps-seed-v1` completed on clean cc085a0, 2026-10-24T15:27:44.967411Z–15:35:21.689358Z. Cold prefill523.5032TPS passes500. Cold decode16.3327 and continued14.6491 both fail17; `passed=true`, `target_met=false`. No completion notification is warranted.

Independent audit: all four current executable/library hashes match recorded hashes; provenance agrees with results on strict configuration, environment and hashes. Relative to sharedmaps-v1, environment changes are only seed-read-ahead1 and explicit native-replacement0. Exact indexer, fixedq3, strict ratio1, map sharing/buckets1, pagedHEAD1/splits5, direct indexer1, shortlist1024, arena/replay/router1 and blocking waits remain. Actual HIP device0 flags4, GDB exit0, all case exits0, ready/final VmSwap0. No hardware or OS policy was changed.

No SDK was active. Perf attached at15:35:09.362805Z,11.006ms after the continued timed case ended, and sampled only the extra cached diagnostic request. Perf flushed cleanly with no forced kill. Continued reused65663 cached tokens. Timed owner snapshot is valid and records18publications,17hot versions/319,610,880bytes, zero load failures and all native-replacement counters0. Ready owner snapshot is invalid, so no ready-to-timed delta is claimed. Terminal12captures/141replays/0fallbacks include the diagnostic request.

Actual seed reuse is proven by terminal summaries: separate warmup3started/3reused, then main148/148 with zero mismatches, failures or cancellations. Main148 is exactly53cold+29continued+66diagnostic rounds; it is not a timed-only count. Seed matching includes runtime, full history, token, position and slot, and failure uses the unchanged full cohort path; maintained exact keys/history/session tests previously passed.

| Phase | Metric | Shared-map baseline | Seed overlap |
|---|---|---:|---:|
| Cold | rounds / speculative output |56 /127|53 /127|
| Cold | accepted / proposed |71 /110|74 /105|
| Cold | worker READ ms/round |11.258411|10.860434|
| Cold | exposed WAIT ms/round |10.959518|3.584830|
| Cold | full_set ms/round |11.657875|4.232170|
| Cold | full_set excluding WAIT ms/round |0.698357|0.647340|
| Continued | rounds / speculative output |24 /63|29 /63|
| Continued | accepted / proposed |39 /47|34 /58|
| Continued | worker READ ms/round |5.027333|10.813448|
| Continued | exposed WAIT ms/round |4.708042|3.442138|
| Continued | full_set ms/round |5.355458|4.083966|
| Continued | full_set excluding WAIT ms/round |0.647417|0.641828|

The exposed dependency wait shrinks substantially, especially cold, while map-related residual setup stays near0.65ms. READ aggregates seed and remaining-cohort work and may overlap drafting; it must not be added to WAIT or interpreted as exposed critical-path time. Cold accepted yield improves and continued yield deteriorates, so throughput differences cannot isolate read-overlap speedup. The hot roster also differs from the baseline39versions/846MB. Strict arithmetic-preserving seed reuse does not force identical live promotion histories across independent runs.

The adjacent JSON preserves exact request/case boundaries, native summaries, counter scopes and hash verification. No isolated end-to-end speedup or goal completion is claimed.
