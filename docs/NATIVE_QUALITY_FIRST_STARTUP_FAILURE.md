# First owner-quality startup failure

2026-10-20, preserved native source f5d6f83. The real-server attempt failed before HTTP readiness; no sequence verdict, cancellation test or expert publication is claimed.

Startup explicitly admitted16MiB teacher storage and512MiB independent quality workspace in the typed512-token diagnostic profile. Required176.573GiB fit available183.808GiB. The guard observed minimum30.074GiB and sent no signals. This was not memory-pressure reclamation or host-reserve exhaustion.

GDB captured SIGABRT following an uncaught std::bad_alloc. The stack identifies PinnedOwnerPool::Upstream::do_allocate, synchronized_pool_resource, PMR float-vector resize, load_teacher, configure_sequence_quality and backend initialization. Although raw teacher data occupy8,273,920 bytes, the production pool allocation strategy exhausted its16MiB mapping. The standalone teacher fixture had used a different monotonic allocator, so its pass did not cover this production behavior.

The server exited255 under GDB's child-result handling; its owned guard and observer were reaped. A second observer waiting to queue a request was intentionally interrupted after verifying server termination; its result explicitly says the request/cancellation test did not run. The preserved binary/library manifest remains under ~/ds41-lucebox-serving/adaptive/build-quality-f5d6f83.

The fix in progress keeps the SAME16MiB promise: a bounded contiguous monotonic teacher subarena within the actual pinned pool, plus the existing journal allocation. The new CPU fixture must use this exact production resource, all16 actual teacher vectors and the full journal, with lifetime and real mlock/capacity checks. Configuration exceptions must be caught rather than terminate. No repeated full-model load is warranted until that representative fixture passes.

Evidence: records/native-quality-f5d6f83-server.log contains the native stack; guard.json, observer.json/log and interrupt.json/log record the stopped checks. These failures supersede any inference from CPU-only teacher tests that production startup had already been verified.

## Production teacher fix and first live retry

Native5c6a428 fixes the teacher resource using the exact production helper. Its representative CPU fixture reproduces the old bad_alloc at14,675,976 upstream bytes and verifies the replacement: all16 actual vectors plus1,893,760-byte journal use11,331,744 bytes of the same16MiB mapping, with physical lock/refund and resource-lifetime checks.

The retry configured the teacher and started HTTP successfully. A request was queued while metrics showed one idle-monitor activity and no foreground requests. It returned “The capital of France is Paris.” (8tokens; prefill1126.4ms, decode574.1ms, strict7-forward rate12.19TPS). However the monitor failed closed during its first seed, so this is NOT a completed cancellation/recovery or sequence-baseline pass. The publication gate remained closed, pending/confirmed/rollback counts stayed0, readiness remainedtrue and poisoned=false. Final sampled VmSwap was0. The16GiB guard observed minimum29.050GiB, sent no signals, and the owner stopped the server with normal exit0.

The new failure reports host151,582,184B/device120,223,872B, peak322,137,704B and rejected50,331,648B against512MiB. This is not evidence that512MiB was exhausted: source review and a small actual-StepGraph CPU reproduction identify a missed destruction/refund path. step_graph_destroy freed actual context/allocator storage while stale ledger keys remained. The next48MiB context reused an address and triggered duplicate-key rejection. The fix needs exact destruction-lifecycle tests and precise rejection-reason logging, not a blindly larger quota.

Retry evidence: records/native-quality-5c6a428-server-retry.log, observer.json/log, final-metrics.json, guard.json and launch.json. No durable sequence result was written.

## Destruction fix and further cleanup audit

Native da4dd1c fixes the actual GGML-context/graph-allocator destruction gap and adds precise rejection diagnostics. Its640-cycle actual-StepGraph CPU fixture passes without raising512MiB or the512-entry tracker. The next live attempt again served the queued Paris request and remained ready/unpoisoned, but did not complete a sentinel. It reported a byte-limit rejection (not duplicate/table exhaustion): host322,673,976B/device170,905,344B, peak525,259,576B, rejected48MiB against512MiB,48entries.

Independent source review found another unrefunded allocation kind: StepGraph's external meta_arena vector, grown by the quality budget and physically cleared/shrunk on destruction. The follow-up tests must use that actual vector/external-context path, as well as internally allocated contexts. Both memory workers are auditing all remaining grow-owner lifetimes before another full-model run. Until that audit is complete, this report does not infer that the real private workspace needs more than512MiB merely from stale-charge failures.

The server was intentionally stopped and exited0; its guard sent no signals. All owned server/watchdog/observer handles were reaped. Exact evidence is records/native-quality-da4dd1c-{server.log,observer.json,observer.log,final-metrics.json,guard.json,launch.json,manifest.json,results.json}. The true integrated idle-check peak and durable quality gate remain unqualified.

## Complete lifetime refunds and phase transition

Native0479592 includes the external metadata and remaining host-vector physical retirement/refund audit, each covered by actual allocation-owner CPU fixtures. Its live retry still failed at the same byte limit: host322,673,976B/device170,905,344B, peak525,259,576B and rejected48MiB. It served the queued foreground request, but wrote no durable baseline. The16GiB guard observed minimum28.620GiB, sent no signals, and the server exited normally after intentional stop. This rules out the lifetime-refund patch alone as sufficient for this quota.

The next isolated change01db201 calls the existing prefill-scratch release helper after successful seed logits and before continuation. This mirrors ordinary serving's phase transition. Its actual CPU cache fixture verifies KV/compressor/index/HC bytes and counters remain unchanged while160MiB private metadata is physically retired/refunded; it is not a numerical model proof. The next live retry retains512MiB and must establish that proof; no quota increase is used.

The01db201 live run reached seed scratch release and continuation graphs, but still hit the same512MiB limit: tracked host335,578,288B/device152,602,240B, peak519,860,784B, rejected48MiB with50entries. A queued foreground request completed; no durable baseline or publication verdict was produced. Guard minimum28.499GiB, no guard signals; intentional termination exited0. Next action is a small graph-lifecycle/capacity-growth reproduction to distinguish true simultaneous graph storage from conservative retained charges. Neither lifetime refunds nor seed release alone resolves the quota.
