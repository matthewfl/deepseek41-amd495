# Serving fairness and persistent prefix-cache work

This is the active implementation and acceptance checklist for the November 12
request. The earlier single-conversation decode and expert-churn results do not
qualify this multi-client work.

## Required outcomes and evidence

1. **Thinking levels:** inspect DS4.1 prompt rendering and request parsing for
   Chat Completions, Responses and supported client dialects. Document supported
   levels and their actual model-facing effect. Test overrides, malformed values,
   emitted reasoning/content separation, and real requests.
2. **Fair scheduling:** four active slots must fairly serve 1–10 clients,
   including a decoder interrupted by a large arriving prefill, multiple prefills,
   queued long generations, cancellations, tool continuations and thinking modes.
   Record queue delay, TTFT, inter-token stalls and per-client progress. A passing
   aggregate TPS is insufficient. Include seeded randomized scenarios and real
   engine tests, not only mocked HTTP scheduling.
3. **Reusable RAM/disk KV:** configure idle lifetime (default 24 hours, support
   8 hours), release idle cache memory for active sessions/experts, asynchronously
   spill and restore validated DS41 KV/state, and share prefix chunks (target 512
   tokens). Different suffixes must reuse a matching prefix. Cache loss/corruption
   may cause safe recomputation; never restore mismatched model/layout state.
   Disk must be bounded/expired and must not block unrelated active decoding.
   Verify RAM hits, disk hits after eviction/restart, prefix sharing, expiry,
   cancellation, corruption and memory-pressure behavior. Existing legacy snapshot
   serialization does not yet prove support for the adaptive paged engine.
4. **Capture error:** reproduce and fix `adaptive prefill capture requires one
   fenced preferred-version layer slice`, preserving version leases, journal
   correctness and numerical behavior. Include small synthetic boundary tests
   and a real cached continuation.
5. **Clean branches:** retain useful experiments on develop; produce a clean
   server-focused master, clean obsolete worktrees/branches safely, preserve
   existing work/evidence, validate both resulting branches and commit changes.
6. **Completion:** audit every item against current evidence; notify only once
   the complete requested work is done using ~/notify-matthew.sh.

## Initial evidence

The live service has four slots and the configured 460800-token capacity.
The launcher unconditionally passes `--disk-prefix-cache off`. Its native parser
also only accepts off. The adaptive prefix store retains a small bounded set of
RAM checkpoints and does not expose the legacy backend snapshot-slot protocol
used by the existing disk cache. This needs an actual paged-cache integration.

Bulk prefill currently uses an exclusive phase handoff, retiring gathered graphs
and deferring all decoders until the staged prompt completes. Therefore even FIFO
admission cannot guarantee decode fairness during a large prefill. Required work
includes bounded execution quanta and owner/workspace scheduling, not just queue
ordering. Likewise 10 long-running clients require admission/active-slot fairness
rather than waiting indefinitely for the same four generations to finish.

The journal reproduces the capture failure on request resp_0000000000000022:
34532 prompt tokens, 34115 restored, 416 bulk tokens, 128-row chunks, one existing
decoder. Position 34115 is 3 modulo the 64-token numerical grid. An internal
chunk can end 3 rows after a causal-cone cutoff. The grouped capture path rejects
1–5 effective rows, even though the outer chunk was >=6. Candidate fixes must
preserve valid HC inputs, absolute coordinates, version leases and exact journal
ranges; simply removing the guard is insufficient.

Thinking support exists in request parsing and DS4.1 rendering, but mappings and
real multi-client behavior still need verification. Current DS4.1 renderer maps
low/high/max to numeric model budgets and supports numeric budgets internally.

## Capture correction in progress

Adaptive bulk capture now retains up to five extra rows when a causal slice
would otherwise have fewer than the six rows its grouped operator requires.
All original coordinates/required rows remain intact. The metadata sizing path
and cohort execution use the same slice rule. The lease/journal guard remains
strict. CPU tests sweep position residues/chunk sizes and verify that added HC
inputs lie in the prior layer's computed region, including the exact reported
34115/128/34531 case. A small GPU fixture reproduces thin slices using 129-row
chunks and passes retained-state and next-token numerical checks. A real cached
continuation at the reported geometry still needs qualification after restart.
The other feature/fairness/cache/merge requirements remain open.

Request history metrics also incorrectly label adaptive prefix restores as
cache_hit=false. Correct metrics are required for the new RAM/disk cache tests.

## Thinking and metrics unit verification

The real request-resolution helper and DS41 renderer now have CPU tests for
low=50, high=75 and max=100, using both reasoning_effort and reasoning.effort,
plus none and explicit thinking.budget_tokens. The installed pi model already
advertises reasoning=true; live thinking/content tests remain to be done.
The real HTTP completion-cache lifecycle test now verifies /metrics marks a cold
request as cache_hit=false and its restored continuation as cache_hit=true.
Scheduler perf records previously forgot to copy that flag from timing metadata;
the correction passes the HTTP regression.
