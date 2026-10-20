# First live session qualification: useful partial result and two gaps

2026-10-20, immutable native0263827 (full source/hash/library/env identity in records/native-session-0263827-execution.json), context512, four slots,64MiB separately admitted pinned quota, noMTP. The baseline used the15-position EOS-bounded official teacher and zero-regression startup-anchor policy. Server stopped intentionally with normal exit0;16GiB memory guard observed minimum28.094GiB available and sent no signals. ProcessVmSwap was0 in observed samples, not a whole-host swap claim.

## What passed

Independent manual HTTP checker:7semantic passes,0fails,0unscored. Four continuation requests restored cached prefixes and computed a new suffix. Both conversations retained their nonce after switching A→B→A. Native expert publications occurred during the test, and a session reused cached state across observed publication. Client closed a stream; server explicitly logged client_disconnect, then a fresh recovery request succeeded.

Strict short-context decode rates, using (completion_tokens−1)/decode_seconds, were12.19–12.85TPS across the seven completed requests. This is not64K qualification. Prefill sizes25–96 were intentionally small and are not comparable to the500TPS long-prefill target.

## What did not pass or was not covered

The quality baseline FAILED CLOSED during cold sequence evaluation: observed global GPU free-memory decline exceeded512MiB, although tracked host19,024,272B/device128,054,400B/peak196,872,720B remained below the tracked quota. No hot expert was loaded at failure (steps0,published0,hot_bytes0), excluding promotions as its cause. Cached backend scratch/BLAS/graph allocations are plausible untracked contributors; actual allocator provenance must be measured. The prior successful baseline followed a foreground interruption/warmup, so it does not prove cold512MiB private sufficiency. No quality gate was opened or learned update confirmed in this run.

The checker proved ancestor-prefix reuse, NOT generated-answer reuse: immediate A cached34/71tokens, immediate B34/72; later A70/94 and B34/96. Logs show ordinary inline snapshots, no generated-turn live alias. Source review found remember_agent_turn admitted tool turns only. Ordinary-chat generated-state caching is being added behind the explicit agent-turn option, with a stronger checker requiring an agent-turn hit beyond the preceding prompt length. The original report remains unchanged evidence of the weaker check.

The test remains serial; it provides no evidence of fair active2/4-stream generation or64K throughput. Snapshot storage helper/physicalpin tests remain separate component evidence.

Artifacts: records/native-session-0263827-http-independent.json, -baseline.json, -final-metrics.json, -guard.json, -server.log, -execution.json. Baseline observer and its dependent waiter exited1; independentHTTPchecker exited0; memoryguard exited0 after server termination. Next full-model load waits for cold allocation accounting and ordinary-chat cache CPU proofs.

Localization correction: the single whole-model-verifier activation log does not identify the failing row. The later18-token seed crosses a different prefill regime; neither this run nor the later pool trace proves that the first q1 allocated the excess scratch. The attribution is to the cold sequence job until per-row instrumentation/component reproduction resolves it.
