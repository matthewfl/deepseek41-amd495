# Integrated64K admission: bounded source review

Native source02638277,2026-10-20. No production changes, GPU probes or cap reductions. This supplements QUALITY_WORKSPACE_PHASE_PLAN.md; that proposal remains unimplemented.

Root's quoted cold available184.463GiB versus required184.636GiB leaves0.173GiB deficit with normal16GiB workspace,8GiB future MTP,8GiB host reserve,512MiB quality and64MiB sessions. Replacing512 quality with384 and sessions64 with0 saves192MiB=0.1875GiB, nominal margin~14.8MiB. This is arithmetic for that sample, not stable headroom. Removing sessions also removes a feature; it cannot qualify the final integrated configuration. A long-context multi-session quota near1GiB makes this workaround inadequate.

## What current code actually reserves

`deepseek4_loader.cpp:2480–2505` separately adds quality teacher/workspace and persistent snapshot quota to weights+futureMTP+inferenceworkspace+host. `sequence_quality_admission.h:14–18` permits an explicit16..512MiB quality cap. A384MiB trial is honest if that cap is latched and enforced; it must fail/defer on exhaustion rather than silently allocate outside it. The last306MiB tracked peak is useful evidence but not proof of sufficient capacity for all cohorts, shapes and both assessments. `sequence_quality_owner.cpp:347–361` separately rejects a private device-use delta exceeding the cap. Backend scratch/native executables and CPU capacities need a complete bound before calling the ledger an exhaustive total.

The quality ledger at `sequence_quality_owner.cpp:82–86` is currently Category::AdmittedPersistentSessions: its startup-admitted capacity is spendable subject to physical pressure/shared bookings. It is **not** an inference-workspace subset. A shared physical counter prevents two ledgers spending the same cached physical headroom; it does not permit deleting a startup promise or transferring the same mandatory workspace twice.

## Concrete transfer hook already exists for MTP

`deepseek4_dspark_spec.cpp:312–334` has MtpDecodeWorkspacePhase: credit=min(actual_trimmed,256MiB), ReleasedWorkspace release followed by acquire on exit; failed reacquisition poisons inference. Entry at1285–1299 synchronizes target/draft streams, releases prefill scratch, retires draft captures, and calls the backend pool trim for an actual returned-byte receipt. Its lifetime encloses snapshot lifetime. A VMM pool or retained gallocr arena returning no physical bytes cannot supply credit. This existing256MiB receipt cannot simultaneously authorize quality512MiB.

Minimal first production transfer would add one owner-exclusive inference-workspace phase bank, with modes serving/MTP/quality/recovery and an allocation epoch. At quality entry close GPU execution admission (queued HTTP guards are not active GPU users), synchronize, retire all address-dependent captures, release disposable prefill arenas, trim, and consume a one-use receipt. Create the quality ReleasedWorkspace ledger initially fully committed, then release only min(receipt,privatehardcap). Insufficient receipt defers quality. Teacher16MiB, persistent snapshots and futureMTP8GiB remain independently admitted; never count them as free scratch.

Incremental quality may retain its phase across rows only while the GPU owner remains closed. Foreground arrival cancels the job: synchronize, retire private captures, destroy sandbox/arenas/host vectors and phase-created backend caches, return all bookings, reacquire the exact inference promise, invalidate samples, then execute the request. Unknown retained scratch must stay charged. All exception/cancel/shutdown exits need the same ordering. MTP and quality cannot acquire independent transfer tokens, even though their physical ledgers are shared.

## Why startup still needs an explicit proof

An actual-free receipt may not exist before the first inference. That is acceptable: start with compact publication closed, serve a bounded foreground request, then run baseline quality only after sufficient scratch can genuinely be released. Alternatively a never-materialized workspace certificate needs a full domain bound: retained CPU/GPU scratch+other mandatory workspace+quality cap <=16GiB. Raw hipMemGetInfo minus aggregate main buffer size is unsafe when weights include hostmapped/spilled memory not charged to that device counter. Idle alone is not evidence.

The existing CPU fixture in QUALITY_WORKSPACE_PHASE_PLAN.md proves logical receipt/refund behavior only; it does not qualify actual native scratch coverage, graph retirement or exclusive scheduling. Required next source implementation is the single phase bank plus allocation-domain coverage, followed by a small real graph cancellation/retained-shape fixture before another full model load. This can remove the extra512MiB quality startup promise legitimately. It does not remove the additional~1GiB long-session promise; that still needs real capacity or a separately bounded optional session policy.

Recommendation: do not reduce the host reserve, discard MTP accounting, or claim all integrated features from a session-disabled speed run. Preserve strict admission. A manually explicit384MiB quality/no-session diagnostic can test a narrower configuration, but the durable solution is measured exclusive workspace transfer and honest independent session capacity.
