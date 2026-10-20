# First owner-quality startup failure

2026-10-20, preserved native source f5d6f83. The real-server attempt failed before HTTP readiness; no sequence verdict, cancellation test or expert publication is claimed.

Startup explicitly admitted16MiB teacher storage and512MiB independent quality workspace in the typed512-token diagnostic profile. Required176.573GiB fit available183.808GiB. The guard observed minimum30.074GiB and sent no signals. This was not memory-pressure reclamation or host-reserve exhaustion.

GDB captured SIGABRT following an uncaught std::bad_alloc. The stack identifies PinnedOwnerPool::Upstream::do_allocate, synchronized_pool_resource, PMR float-vector resize, load_teacher, configure_sequence_quality and backend initialization. Although raw teacher data occupy8,273,920 bytes, the production pool allocation strategy exhausted its16MiB mapping. The standalone teacher fixture had used a different monotonic allocator, so its pass did not cover this production behavior.

The server exited255 under GDB's child-result handling; its owned guard and observer were reaped. A second observer waiting to queue a request was intentionally interrupted after verifying server termination; its result explicitly says the request/cancellation test did not run. The preserved binary/library manifest remains under ~/ds41-lucebox-serving/adaptive/build-quality-f5d6f83.

The fix in progress keeps the SAME16MiB promise: a bounded contiguous monotonic teacher subarena within the actual pinned pool, plus the existing journal allocation. The new CPU fixture must use this exact production resource, all16 actual teacher vectors and the full journal, with lifetime and real mlock/capacity checks. Configuration exceptions must be caught rather than terminate. No repeated full-model load is warranted until that representative fixture passes.

Evidence: records/native-quality-f5d6f83-server.log contains the native stack; guard.json, observer.json/log and interrupt.json/log record the stopped checks. These failures supersede any inference from CPU-only teacher tests that production startup had already been verified.
