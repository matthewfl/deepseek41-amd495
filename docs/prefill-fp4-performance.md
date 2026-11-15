# Adaptive FP4 prefill performance investigation

Goal: exceed 500 uncached prefill tokens/s while more than 50% of routed expert selections use native FP4, on sequences through 128K context. Measure the two properties over the same prefill interval; a historical whole-session precision share is insufficient.

## Initial evidence — 15 November 2026

The preceding Pi-10 qualification reached 56.44% FP4 over prefill/decode/verification combined, but completed-response prefill averaged only 26.9 tokens/s by prefill duration. This is not proof of prefill-only FP4 coverage or the new throughput goal.

The actual server journal shows 128-row bulk chunks despite a 2048-row configuration. Workspace growth to 16K, 32K and 40K history retained 128 rows. Code inspection found that `ds41_workspace_preferred_rows` capped new bulk sizing at the initially admitted row count. An initial 128-row admission therefore remained a throughput ceiling even after adaptive replacement freed original expert storage.

The correction requests configured rows for new bulk sizing, preserving current rows for decode-only growth and the image policy. It does not bypass sizing proofs, physical memory admission, execution fencing or pressure limits. A model-free regression asserts recovery when both startup and current rows are 128; it failed on old policy and passes with the correction. Live throughput qualification is pending. Existing preferred-profile timeout fallback remains in place.

Artifacts: `state/qualification/prefill-fp4-20261115/`. The fresh 8192-token isolated baseline against the old running process completed in 140.415 seconds: **58.34 prefill tokens/s**, with no prefix reuse. It still used 128-row chunks. No exact request-wide FP4 share is claimed for that baseline because its counter recorder was not started before the request. The corrected binary has been built and the idle service restarted; it is loading its cold resident baseline. Restart discards prepared replacement tiers, so early post-restart precision is not directly comparable to the warmed Pi run.

## Paired speed/precision qualification

`tools/qualify_prefill_precision.py --context-tokens 8192 --output NEW_DIRECTORY` records initial/final exact committed expert counters, metrics, prompt, request timing and assessment. It requires an otherwise idle server, inserts a fresh prompt nonce, and rejects cached-prefix or speculative results. Two generated tokens can account for at most 480 expert selections (40 layers × 6 routes × 2); subtracting that maximum from the native numerator, while retaining the full denominator, gives a conservative prefill-only FP4 lower bound. Both >500 TPS and >50% lower-bound coverage must pass in the same interval. An asynchronous journal tail must stabilize before final accounting. This check does not establish general quality equivalence. Four CPU harness regressions cover threshold/decode contamination and invalid samples.

## Larger batches and quiet-idle workspace oscillation

The first corrected cold-process request used 1280-row chunks and measured **302.73 TPS** at 8192 tokens, with a conservative **12.24% FP4 prefill lower bound**. That is a diagnostic improvement in batch geometry, not a controlled comparison to the old warmed roster and not attainment of either target. Artifacts: `fixed-8k-cold/`.

The following 16K coding request measured **162.13 TPS**, with an **11.71% FP4 lower bound**. The journal shows an idle workspace shrink from 16K to8K history followed by a failed attempt to reclaim1280-row capacity. After2120ms it retried at512rows and used that smaller class throughout prefill. Native experts were being prepared in the background; their sole-copy demotion first needs an IQ1 replacement, so reclaiming the budget consumed during idle is slower than dropping an overlay. This establishes a scheduling/admission problem independent of kernel instruction tuning. Artifacts: `fixed-16k-profiled/`. The attempted late profiler attachment produced no trace files; no GPU kernel timing or uninstrumented comparison is claimed from that attempt.

The next correction retains the already-proven history/rows admission budget across quiet idle gaps. It retains the budget, not a maximum-context KV allocation. Actual host pressure still shrinks toward the warm floor; canceled growth transactions still settle first; dormant vision removal retains the current text history/rows. Reproducible graph owners retire under the existing sole idle-owner guard only when publication/demotion/old-reader retirement work exists, so quiet capacity retention does not pin old expert versions. Routine usage sampling and quiet pressure polls do not discard warm graphs.

The actual-backend quiet-idle regression fails on old code (it tries to rebuild/shrink toward8K even without pressure), then passes with the correction. Five focused CPU checks passed; the additional actual expert-worker test plus three focused CPU checks passed in9.38seconds. The GPU fixture checks that in-flight preparation/sampling alone does not request graph retirement, while a READY output does. Independent read-only code review found no additional defect. Post-deployment throughput remains pending; no >500 TPS or >50% result is claimed yet.

## Profile capture setup

Late attachment to a process without startup SDK support returned success but yielded no trace. A tiny existing AMD HIP attachment fixture, with startup opt-in and an explicit local SDK library path, produced **6 actual kernel events**. The ordinary launch wrapper had stripped that library path even with explicit `--profile`; it now preserves it only for an opted-in profiling launch (31 launcher tests pass, including a regression that failed before this correction). Normal serving continues to strip inherited library overrides.

The current service has a temporary user-systemd drop-in at `~/.config/systemd/user/ds41-server.service.d/90-profile-attach.conf`, enabling startup attachment and ROCTX ranges with the verified local SDK path. It does not collect a trace until the controller explicitly attaches. Remove that investigation drop-in after profiling work; this is not a required deployment configuration. The service is loading code `55d40054`; the launcher fix is `9dbab5a2`. A bounded controller queues untraced8K, profiled16K coding and untraced16K coding tests after startup. Its live status is `quiet-fixed-status.json`; no result is claimed until its per-case artifacts exist.

## Verified trace and remaining capacity loss

With startup attachment working, the10-second16K coding trace contains **24,694 actual kernel events**. Its first-to-last kernel span is10.168886s and union9.772820s (96.1% occupied; this is not hardware compute utilization). Compact gate/up/down kernels consume4.71986s in summed intervals, attention1.36821s, and the leading dense GEMM1.16255s. Small-column compact gate/up alone takes2.34993s, versus0.59218s in its larger-column counterpart. These data support improving matrix batch geometry; eliminating host launch gaps alone cannot supply the required speedup. Raw trace and exact names are in `quiet-16k-profiled-trace/` and `profile-initial-kernels.json`. No marker trace was produced, so semantic operator-role attribution is not claimed from these tables.

The completed quiet-idle matrix measured321.58TPS/0.52% conservativeFP4 at8K,263.86TPS/11.32% in the profiled16K run, and172.23TPS/21.29% in the following untraced16K run. The first16K prefill retained1280rows, but decode history growth16K→32K then retried at512rows after2312ms. The following prefill inherited512rows. These are diagnostic cold-adaptation observations, not a controlled speedup or passing qualification.

Accounting isolates another transfer: first dormant-vision rebinding reduced the bank from14.164GB to11.264GB, freeing budget that native upgrades consumed. The next change retains **already admitted capacity** for quiet nondecreasing history/rows when removing a role such as dormant vision. It still releases capacity for actual pressure or a smaller row/history fallback, preserving the escape from an oversized unallocated promise. Publication includes retained extra capacity in the ledger; it does not authorize unproven tensor allocations. No KV maximum-context allocation is added.

A usable cached1280-row profile also prevented the configured2048-row shape from ever being requested. Preferred shapes are now proved asynchronously for all planned history candidates plus the cached covering history, while the current proven fallback continues. Failed proofs remain cached by shape; a bounded diagnostic reports capacity and kernel-pool limits. Independent read-only review found no concrete defect. The focused CPU suite passes; live post-deployment results remain pending. No >500TPS/>50%FP4 claim is made.

## Optional maximum-context proof failure

The capacity-retention deployment failed before accepting requests: 2048-row proofs succeeded through262144 history, but the460800-history shape exceeded the fixed admitted kernel pool. The startup loop treated this optional resource-limit result as fatal, unlike the asynchronous proof worker. No new throughput result was produced. The service's automatic retry was stopped while rebuilding.

Prewarming now excludes only the explicitly typed kernel-pool resource limit, records that history/row pair as unavailable, and continues proving smaller shapes. Unexpected graph/sizing exceptions still fail startup; runtime admission and the kernel-pool ceiling are unchanged. A CPU regression covers accepting the exact pool boundary, excluding an oversized shape while continuing to a smaller shape, and propagating an unexpected sizing exception. Four focused CPU checks pass. Live qualification remains pending.

## Coding-workload locality bound

Offline analysis of the completed quiet16K coding interval finds891 experts sufficient to cover strictly more than50% of its selections in hindsight; the busiest1024/1600 experts cover53.31%/64.59%. This supports testing a genuinely adapted roster before rejecting the FP4 coverage target. It does not establish the runtime will select that roster, or measure FP4 coverage on the next prompt. The interval includes the two output tokens. Exact counts and limitations are recorded in `coding-locality-bound.json` alongside the qualification artifacts. No roster is pinned or manually promoted.

## Capacity-retention deployment and remaining discovery gap

Server1750498 completed startup. Fresh8K measured310.54TPS with12.44% conservativeFP4; first16K coding measured249.31TPS with5.01% conservativeFP4. Both gates fail. History growth retained1280rows and the14163947520-byte bank rather than falling back to512rows. These cold runs have different adapting rosters and are not controlled kernel comparisons.

The live journal has no preferred2048-row proof despite a configured2048-row chunk. Code review confirms two scheduler gaps: `service_workspace_control` only updates bulk provenance when the selected growth slot changes, so gathered then bulk consideration of the same slot can lose `recover_rows`; history-ready bulk is excluded from growth selection entirely, so it never asks the backend to discover larger shapes. Independent read-only review confirms both. Planned correction separates asynchronous metadata discovery from physical admission, preserves runnable current geometry while proofs are pending/unfunded, and records the selected candidate purpose explicitly. A warmer paired measurement is queued before another deployment so prepared expert tiers are not discarded prematurely.

The third cold16K request completed at242.95TPS/10.31% conservativeFP4. All three retained1280rows and the14.164GB bank through32K admission. Background adaptation then began with141 native experts. A bounded45-minute/1600-native observation is followed by one fresh16K paired measurement; a four-minute no-progress interval stops that controller for inspection.

The selected growth candidate now carries bulk provenance directly. A CPU regression verifies that gathered-then-bulk discovery of the same slot retains row-recovery intent, repeated gathered discovery cannot erase it, and choosing another shorter nonbulk producer clears it. This correction is not yet deployed: the current warm process is deliberately retained. Separate discovery for already-history-ready bulk remains to implement.
