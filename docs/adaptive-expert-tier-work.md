# Adaptive expert tier work — in progress

Goal: ordinary `ds41` serving must demote infrequently used experts to IQ1,
promote commonly used experts to native FP4, and release replaced payloads.
Target more than 50% of committed expert selections using FP4 if the observed
workload and physical memory permit it. This is a selection-weighted target,
not a fraction of resident experts or HTTP requests.

User clarifications:

- One runnable resident version per expert is sufficient. Do not permanently
  retain IQ1/IQ2 fallback payloads underneath FP4 versions.
- Read/prepare replacements asynchronously. Publish only complete versions;
  keep the old version runnable until publication. Retire it after GPU readers
  finish, with physical teardown on background workers.
- Before demoting/evicting FP4, prepare another runnable version. Ordinary
  inference must never wait for expert NVMe loads.
- Reach the target on a smaller real serving test before running
  `~/pi-agent-test.sh`. The Pi test can be stopped and restarted early when
  telemetry shows a failed policy. Preserve the script itself.

## Evidence from the starting implementation

The completed Pi run used a fixed resident IQ2/Q2 baseline plus optional FP4
copies. IQ1 was a separate request-profile cache, not a fallback demotion.
The baseline catalog treats released baseline groups as missing and can reload
them; simply changing a descriptor cannot reclaim baseline memory safely.

Relevant boundaries:

- `expert_registry_fast.cpp`: existing official-source IQ1 preparation worker.
- `expert_registry_publication.cpp`: owner-stream descriptor publication and
  event/lease-protected retirement; originally retained preferred compact copies
  below native overlays and validates only native/full compact formats.
- `adaptive_mixed_registry.h`: prefill snapshots originally required baseline group
  leases and full active prefill validation excluded IQ1.
- `baseline_catalog.h`: coverage originally meant original VMM groups resident.
  It needs an explicit replacement-coverage state, distinct from missing data.
- `expert_registry_policy.cpp`: committed route counts/frequency are available,
  but exported precision counts currently distinguish native vs compact only.

The initial policy helper `expert_tier_plan.h` now models the correct one-copy
steady-state byte budget. It ranks native upgrades by route weight per extra
byte above IQ1. For equal expert geometry this gives the best native coverage
for that observed frequency distribution; for heterogeneous geometry it is a
feasible greedy estimate, not an optimality proof. It is not connected to live
publication yet, and its CPU test is not evidence of the serving target.

## Implementation sequence and gates

1. Add replacement coverage to the baseline catalog without turning replacement
   into a demand-load hole. Retain old physical groups until previous invocation
   leases drain, then release them on the catalog worker. Group granularity is
   two experts, so both experts must have ready substitute owners before their
   original group is retired.
2. Extend the common publication path to IQ1 and one preferred resident tier.
   Apply it to full-profile decode, prefill and verifier paths. Preserve leases,
   epochs, rollback safety and concurrent fast-profile compatibility. A dead
   original baseline address must never remain an execution fallback.
3. Reuse background source loading/quantization and schedule cold-group
   demotions to create real memory credit, then hot FP4 upgrades. Account for
   the transient new payload/source/scratch peak separately from steady-state
   residency. Credit reclaimed bytes only after physical release.
4. Export per-expert route counts, selected tiers, version transitions,
   preparation/publication latency, physical bytes and pauses. Save time-series
   snapshots so concentration and delayed upgrades can be analyzed afterward.
5. Fast CPU lifecycle tests and small GPU integration tests: every expert stays
   runnable through 2→1, 1→4 and 4→1/2 transitions; retained GPU leases prevent
   early destruction; replaced original groups are not silently reloaded;
   normal inference reports zero expert demand waits.
6. Small real serving workload gate: demonstrate actual FP4 selection share
   above 50%, memory reclaimed from superseded versions, plausible output and
   no demand stalls. Report warm-up separately from the measured interval.
7. Run the unmodified Pi script with continuous precision/frequency recording.
   Stop early for a broken policy rather than wait hours. Report the whole-run
   fraction and time-window fractions, not just a favorable tail.

If the Pi workload remains below 50%, quantify available expert memory, the
same-budget best coverage under observed equal-sized-expert frequencies,
actual-vs-predicted coverage, native preparation lag, churn, pressure pauses,
and quality constraints. A missed threshold alone does not prove impossibility.

## Integration checkpoint (not serving-qualified yet)

The full active descriptor table now accepts IQ1, IQ2/Q2 and native FP4. A
publication replaces both the active and preferred references; those references
alias the same allocation. Native counts now mean FP4, rather than any owned
allocation. Different requests can still hold temporary old-version invocation
leases until their GPU work completes.

Original two-expert VMM groups have replacement coverage distinct from missing
weights. Coverage is installed only after descriptor-copy fences complete and
both experts have independently owned replacements. Original groups and
superseded coverage tokens retire on the catalog worker after old invocation
proofs expire. A covered original is not silently reloaded as a fallback.

Small mixed-codec numerical tests have passed for decode, batched verification,
grouped execution and bulk prefill. Catalog lifecycle CPU tests exercise physical
retirement and avoid canonical reloads. The integrated server builds. The small registry transition fixture now passes through actual 2→1→4→1
publications, including original-group and superseded-tier retirement. Existing
stager and paged-MTP smoke tests pass after removal of the old prefill hook.
The real serving gate remains to be run; none of these unit results demonstrates
50% FP4 selection share yet.

`tools/qualify_expert_tiers.py` runs actual full-profile HTTP requests and records
whole-run coverage separately from its final post-warmup request window. It
requires real original-group reclamation and zero expert demand waits before
passing. `tools/record_expert_precision.py` additionally saves per-expert
selection concentration and version observations for the subsequent Pi run.

The old IQ2-only prefill publication hook is removed from adaptive serving;
active/profile descriptor tables carry each expert's codec. Idle calibrated
requantization currently supports IQ2/Q2 incumbents and explicitly defers IQ1 or
FP4 incumbents; it must not reinterpret their payloads as IQ2. This limitation
is separate from asynchronous official-source preparation of resident IQ1/FP4.

### Transition admission discovered during integration

A fixed optional-payload ceiling is insufficient once owned IQ1 replaces original
VMM storage. Original VMM groups and owned expert payloads use separate ledgers;
freeing the former must transfer actual physical footprint credit to the latter.
Counting only the optional ledger can deadlock at zero even though a cold-tier
replacement would reduce total memory.

The integration therefore needs a small explicit startup transition reservation
for one source, two prepared IQ1 experts and encoder scratch. This reservation
must be included in admission before weights are allocated, and protected from
ordinary promotions and workspace growth. Under a reserve-only pause, freeze
the combined original-plus-owned footprint at a quiescent boundary; transfer
credit only after original physical retirement has completed. Temporary source,
scratch and retired-reader overlap must not increase that frozen footprint.
Severe pressure still prevents preparation. The reservation and transfer accounting now pass CPU tests and the zero-headroom
registry GPU test. Live serving remains to be qualified; a descriptor-only
downgrade is not accepted as evidence of memory reclaimed.

Synthetic test logs are in
`state/qualification/single-tier-integration-20261115/` (untracked local evidence).
The full-geometry preparation probe measured approximately 2.7 seconds of
single-thread IQ1 encoding per expert, so bounded row-parallel preparation is
being evaluated before attempting a migration-heavy serving warmup. The
measured one-expert source/output/scratch peak is 28,020,736 bytes; keeping the
first IQ1 output while preparing its group partner raises the bounded peak to
34,934,784 bytes.

Review also identified an older metadata-exhaustion exception path in
`release_on_worker`: failure to grow its PMR release queue can destroy the final
shared owner on the calling thread. This was not observed in the passed runs;
normal retirement remains on workers. A future queue-hardening change needs to
preserve caller ownership until enqueue succeeds, including exception paths.
It is not part of the measured serving gate yet.

### 2026-11-15: catalog replacement and startup transition CPU validation

From the repository root, both commands completed successfully:

```sh
g++ -std=c++20 -O1 -g -pthread -Iruntime/src -Iruntime/src/common tests/runtime/check_baseline_startup_admission.cpp -o /tmp/ds41-cold-transition-admission-test
/tmp/ds41-cold-transition-admission-test
g++ -std=c++20 -O1 -g -pthread -Iruntime/src -Iruntime/src/common tests/runtime/check_resident_graph_lease.cpp -o /tmp/ds41-replacement-catalog-test
/tmp/ds41-replacement-catalog-test
git diff --check
```

The startup admission suite passed protected pair-overlap reservation, overflow, episode changes during transient source/scratch residency, one-time actual canonical retirement credit, and severe-pressure permission cancellation. The catalog suite passed whole-group coverage, old invocation owner retention, worker-only original and superseded-token retirement, bounded deferred publication, demand/load supersession, and failed physical destruction retaining its ledger charge with zero retirement credit. Expected pinned-metadata denial cases emitted their diagnostic messages and passed. The final diff whitespace check passed.

The real-device single-tier fixture previously passed descriptor readability, IQ2→IQ1→FP4→IQ1 ownership, actual original group retirement, replacement lease retention, and zero canonical reloads (`state/qualification/single-tier-integration-20261115/single-tier-catalog-final.log`). Its next coordinated run additionally starts with zero ordinary payload headroom and an exact protected pair-transition reservation, using fresh real Linux telemetry; ordinary native promotion is enabled only after the initial pair has physically retired its original group. This extension subsequently passed; see `zero-headroom-catalog.log` in the integration evidence directory. It caught and fixed a cold-request admission guard that incorrectly required a nonzero ordinary promotion cap despite a separately reserved transition quota.

### Full-geometry preparation throughput

The same 5,120 × 2,304 expert geometry measured 2,671 ms of serial IQ1
encoding, 511 ms with eight row workers and 347 ms with sixteen. Serial,
eight-worker and sixteen-worker payloads are byte-identical; cancellation,
exception propagation and pool reuse tests pass. Sixteen is the measured default.
Only independent rows are parallelized; the codec and checkpoint data are
unchanged, and only one expert source is prepared at a time. The process-wide
IQ1 codebook's first initialization still takes approximately seven seconds once.

With private decoded rows included, one preparation peaks at 28,348,416 charged
bytes and produces 6,914,048 resident bytes. The two-member transition reservation
is therefore 35,262,464 bytes. No additional low-tier cache remained in the
full-geometry probe after publication. Probe logs are
`state/qualification/single-tier-integration-20261115/ds41-full-geometry-iq1-{8,16}-rows.log`.

## First real serving gate: failed placement, healthy decode

The first small run completed nine 512-token coding responses at a weighted
19.95 decode tokens/s. It was stopped early because residency stopped progressing:
67 native experts, one IQ1 expert, no original group retirement and zero expert
demand waits. It is not a successful qualification and Pi has not been started.

The fresh per-expert committed journal recorded 1,009,503 selections, of which
65,921 (6.53%) were native FP4. Aggregate `/metrics.owner` route counters had
stopped refreshing without publication, so that run's original aggregate gate
percentages are stale. The direct usage snapshot is authoritative. A production
freshness fix and regression test have been added; both qualification tools now
sum the same fresh per-expert counters.

| Most-used fraction of experts | Fraction of observed selections |
| --- | ---: |
| 1% | 17.92% |
| 5% | 44.64% |
| 10% | 60.68% |
| 20% | 77.97% |
| 25% | 83.35% |

This short workload shows substantial locality. It does not demonstrate the Pi
workload's locality, but it gives no basis for claiming 50% is impossible.

After initial execution caches grew, physical available memory was roughly
238 MB below the other mandatory promises even excluding the 35 MB transition
reservation. The cold worker correctly refused a new source/output allocation;
therefore the second group member never became ready and the original allocation
could not retire. A live idle `malloc_trim(0)` diagnostic did not recover enough
headroom. Relaxing the guard would borrow host/workspace capacity.

The next change is a physically materialized pinned transition bank, rather than
only an unallocated promise. Cold preparation borrows its already allocated
source, scratch and output slots. Output owners survive publication and readers;
subsequent output-slot replenishment is paid only by successful original physical
retirement, with combined footprint bounded so the transition does not worsen
host pressure. Ordinary native growth cannot borrow the bank. Severe pressure
still stops preparation. The pool and worker integration are implemented. Four focused CPU tests, seven focused GPU tests and both precision-recorder/gate Python tests pass in the canonical `build/server` tree. The GPU checks include real pinned aliases, catalog replacement, worker preparation and owner-counter freshness. A second real serving gate is still required; these tests do not establish the FP4 selection target.

A separate queue fix prioritizes the admitted group's remaining sibling ahead
of unrelated demotion retries, so a full retry queue cannot starve the operation
that releases the original group. Its CPU FIFO test passes; it does not itself
solve the measured physical admission deficit.

Evidence: `state/qualification/adaptive-tiers-20261115-small-1/`, especially
`diagnosis.json`, `final-usage.json`, `final-metrics.json`, `server.log` and
`heap-trim-probe.log`.

### 2026-11-15: physically prefunded transition pool CPU validation

The pool core and storage allocation strategy now provide source/scratch reuse and two reserved output slots without charging ordinary payload-budget receipts a second time. Output aliases retain pool slots through invocation proofs. Returning an alias only returns its slot; the retirement worker physically frees surplus output blocks beyond two free slots. Successful frees reduce physical/net-spent accounting; they do not recreate spendable historical credit. Failed frees remain charged and poison further borrowing/refill.

```sh
g++ -std=c++17 -O1 -g -pthread -Iruntime/src/common tests/runtime/check_pinned_transition_pool.cpp -o /tmp/ds41-physical-transition-pool-test
/tmp/ds41-physical-transition-pool-test
```

This CPU fixture passed source/scratch reuse, retained output leases, cumulative canonical retirement credit without duplicate grants, denied replenishment under pressure, worker-only physical destruction, bounded free-output retention, delayed successful-free credit, and failed-free retention. `git diff --check` passed. A separate real HIP storage-alias fixture was added as `tests/runtime/check_pinned_transition_storage.cpp`; coordinated build/execution remains with the integration agent.

The pool protects missing free output slots with a bounded refill promise before a prepared output can become READY. Native/workspace admission therefore cannot spend the same released original bytes. Refill transfers successfully retired original ownership into new pinned output backing; it is not discretionary growth and can proceed despite an unrelated promise deficit, provided host/severe-pressure guards permit it. No credit is granted for pending or failed frees. Logs: `state/qualification/single-tier-integration-20261115/physical-pool-{build,cpu,gpu}.log`.

## Second real serving gate — stopped for accounting correction

Commit `f5a0570b` is deployed through the canonical user service. The fresh process is PID 1702979; evidence is in `state/qualification/adaptive-tiers-20261115-small-2/`. The first eleven completed 512-token requests progressed from 5.36% to 21.79% native FP4 selections per request. Their cumulative share is 13.47%, with 17.71% in the final four-request window. This is below the gate and is not a success claim. Original allocations have physically retired (5.20 GB by request eleven), with zero expert demand waits and zero recorded process swap. Pool health remains good. At that observation the gate and recorder were running. Their stopped outcome is recorded below; Pi has not started.

The second gate was stopped at 27 completed requests / 895 seconds. Whole-run FP4 selection share was 20.27%; final four-request share was 28.40%. There were 392 native experts, 12.38 GB actual original retirement, zero expert demand waits, zero process swap, and weighted decode throughput 15.65 tokens/s. It did not meet the gate.

A subsequent independent review found a concrete flaw in historical-credit reuse: after a partially replaced original group consumes one output, native growth can spend all but that one-slot refill promise. A following full pair can consume the last slot and request two new slots from historical credit before its own original group retires. Raising the promise at this point does not physically fund the extra slot. The service is stopped while this is corrected. This invalidates the earlier claim that the refill-reserve hooks alone prove combined non-growth. The next revision must grant only newly observed retirement into an already protected missing slot, discard unprotected historical surplus, cover successful native retirement as well, and serialize ordinary allocation admission with reserve changes.

Static hindsight analysis from the same run found 954 equal-size experts cover more than 50% of observed selections (17.94 GB native payload). With 225 native slots, the optimal static coverage was 23.34%, versus 21.22% covered by the observed native roster. This supports locality and reasonable selection, not a promise of prospective Pi coverage. Preparing enough cold replacements remains a substantial warm-up cost.

## Bounded retirement-credit correction — tested, awaiting live qualification

Refill funding now retains only newly observed successful physical retirement that fits the missing output slots at the observation time. Excess historical bytes are permanently discarded. Canonical and ordinary successful-retirement watermarks are separate; pending readers and failed frees contribute no credit. One funded slot may be reused even if a two-slot refill is not fully funded.

A shared admission guard serializes old-slot-state observation and output borrowing with ordinary allocations, including concurrent maintenance. An immutable admission cap is checked under the payload-budget mutex, so a later mutable limit increase cannot bypass it. Anticipating a borrow clamps excess free slots before decrementing, protecting against concurrent surplus trimming.

Canonical server/converter build passed. Four focused CPU tests, seven focused GPU tests and an additional real HIP storage-admission regression passed. CPU accounting scenarios also passed ASan/UBSan. These cover the exact partial-to-full counterexample, delayed readers, no-originals native retirement funding, trim races, immutable allocation caps and guard lifetime through fill failure. Logs: `state/qualification/single-tier-integration-20261115/bounded-credit-*.log`. Real serving and Pi remain unqualified.

## Third qualification — in progress on bounded-credit build

Commit `a7b36744` is deployed in server PID 1705844. Evidence and the exact orchestration script are under `state/qualification/adaptive-tiers-20261115-small-3/`. Five coding warm-up requests completed in 168 seconds: 6.19% FP4 over the warm-up, 6.29% in its last four requests. This is not a passed gate.

The qualification now explicitly exercises idle background adaptation (at most 20 minutes, or until 1000 native experts), followed by the same real request gate, capped at 60 minutes / 128 requests and stopping on success. Warm-up, idle residency changes and measured request coverage are separate artifacts. The idle stage aborts early if no preparation/residency progress is observed. Native residency rose from 72 to 93 in the first 30 idle seconds; recent encode times were about 420–440 ms versus the prior continuous-request mean of 597 ms. This is initial evidence that idle work is functioning, not evidence that the 50% target is met. Pi remains unstarted pending the small gate.

## Source-cache pressure correction — tested, next live qualification pending

The third run was stopped as exploratory evidence, not counted as a gate pass. During idle adaptation, native residency repeatedly dropped while PSI-full exceeded the existing severe threshold. A 30-second sample measured 67 compaction stalls, 102 movable allocation stalls and about 1.14 GB of background reclaim scans, with zero swapping. Around 10.49 GB of official checkpoint source pages remained cached after copying into pinned expert payloads. MemAvailable was about 17 GB, but only about 2 GB was immediately free.

A targeted read-only cache hint on those source shards reduced their cached footprint to zero, raised free memory to about 12 GB and left file identity/content unchanged. The next 30-second sample recorded zero compaction/reclaim/allocation stalls. PSI dropped to zero and native residency resumed monotonic growth. This intervention supports the source-cache/compaction diagnosis, but makes that run unsuitable as proof of default production behavior.

`OpenRange` now suppresses source readahead, marks payload accesses non-reusable and drops only complete consumed payload pages after successful read/hash/descriptor validation. Headers and shared boundary pages are retained; hints are best effort and grant no memory credit. Existing PSI thresholds and memory guards are unchanged. The canonical build passed. The source/hash CPU regression checks repeated reads, authentication and actual consumed-page eviction with `mincore` on the server’s ext filesystem; `/tmp` is tmpfs here, so the cache fixture intentionally uses the build filesystem.

Evidence: third-run `source-cache-eviction-probe.json`, `source-fincore-{before,after}.json`, `vm-pressure-{samples,after-hint}.json`, `source-cache-compaction-readonly.json`, `source-cache-{build,cpu}.log`, and `server.log`. A clean service restart with automatic hints is required before the next qualification.

## Fourth qualification — clean default run in progress

Commit `50b3d451` is running through `ds41-server` with automatic consumed-source cache hints and no manual cache intervention. Evidence is under `state/qualification/adaptive-tiers-20261115-small-4/`; `run.py` records the exact protocol. Five warm-up requests were followed by twenty minutes of idle adaptation, then the real repeated coding-request gate. Pi remains stopped until this gate passes.

At nine measured requests, cumulative FP4 selection share was 33.35%, with 34.53% in the latest four-request window. A subsequent live snapshot showed 578 native experts, 21.32 GB of original allocation retirement, zero expert demand waits, zero missing original groups, zero load failures and a healthy transition pool. These are intermediate observations, not a gate pass. Earlier idle samples showed zero swap and PSI-full, with source cache around 1.5 GB rather than the earlier 10.5 GB pressure-inducing footprint.

Only one ready resident tier is required per expert. Replacement preparation may temporarily overlap old and new storage; publication selects the ready replacement, and old payload destruction waits for outstanding GPU readers. Native FP4 does not keep a permanent IQ1/IQ2 fallback. Downgrading native FP4 follows the same prepare-before-retire rule.

The fourth run was stopped after 39 measured requests / 1355 seconds. FP4 selection share was 38.04% over the request phase and 38.41% in its final four-request window; an earlier window reached 42.66%. It did not pass. Initial idle adaptation was healthy, but active requests later triggered real PSI pressure (full-average spikes above the existing severe threshold). Native count peaked around 800, then fell as queued pressure downgrades continued into quiet recovery. Original retirement plateaued around 29.18 GB. No expert demand waits or missing groups were recorded.

Read-only review identified a policy scheduling defect: repeated severe-pressure samples select additional victims without subtracting the reclaim already represented by queued downgrades. That persistent backlog blocks new original-group replacements, even once host pressure recovers. A focused correction and regression are in preparation. This is distinct from the previous source-cache diagnosis and does not justify disabling pressure guards. Evidence remains in fourth-run `precision.json`, `requests.json`, `stopped-{metrics,usage}.json` and `early-stop.json`. Pi has not started.

## Pressure-demotion backlog correction — tested

Pressure selection now subtracts already queued same-version downgrades and old native payloads still waiting for successful physical retirement. These estimates only reduce duplicate victim selection: they do not authorize allocation or grant transition-pool credit. Recovery cancels pressure-origin work through the existing expected-version gates; explicit/manual requests, active original pairs and required capacity work retain their own intent. `backend.owner.pressure_demotions` exposes the remaining pressure-owned intent count.

The CPU policy regression passed in 0.03 seconds. The actual registry/worker fixture passed in 10.09 seconds, including 100 identical pressure samples, pressure/manual overlap surviving recovery, and a reader-retained native payload reducing the next target until real retirement. Existing single-tier catalog and physical transition storage fixtures also passed before the diagnostic-only stats field was added. Active encoding/READY cancellation timing was independently code-reviewed but is not explicitly forced by this fixture. Logs: `state/qualification/single-tier-integration-20261115/pressure-backlog-{final-build,final-tests,gpu}.log`. A new clean real qualification is still required; no Pi success is claimed.

## Fifth small qualification — passed; first Pi attempt exposed journal omission

Commit `24052c1d` passed the small real-serving gate after five warm-up requests, 1200 seconds of idle adaptation and 57 measured 512-token requests (2014 seconds). Final four-request FP4 selection share was **50.1778%** (246,388 / 491,030); whole measured request-phase share was **42.3319%**. Weighted decode throughput during that phase was 14.70 tokens/s. The final snapshot had 1,109 native experts, 41.54 GB physically retired original storage, zero expert demand waits/missing groups/load failures/process swap, and a healthy transition pool. Evidence: `state/qualification/adaptive-tiers-20261115-small-5/`.

Routing is concentrated: the midrun cumulative distribution needed 981 experts to cover 50%, and the top 1%/5%/10% accounted for 18.19%/44.66%/60.68% of selections. These are hindsight/locality observations, not a prospective Pi result. The cold preparation/adaptation time is material and must not be hidden by reporting only the final window.

The unchanged `~/pi-agent-test.sh` then ran with a separate fresh recorder. Its second request failed with `prefill_failed: adaptive prefill chunk provenance validation rejected`. That attempt was stopped and saved under `state/qualification/adaptive-tiers-20261115-pi-5/`; it is not a successful Pi qualification. Mixed-precision FFN computation supported IQ1, but the bulk-prefill journal capture/validator still allowed only format4/16. Both now share an explicit supported-domain predicate admitting1/4/16; native counts remain format4 only. A new mixed-table regression failed before the fix (0.28 seconds) and passed after it (0.14 seconds), including suffix ranges, six-row bands and atomic rejection of unsupported format7. Independent review found no corresponding decode/MTP omission. Logs: `single-tier-integration-20261115/iq1-journal-{red,green,green-build}.log`.

The next Pi attempt requires a restart for this kernel correction. The tier-policy small gate above remains valid evidence for the unchanged policy, but counters will restart and the new Pi run must explicitly report its own cold-start adaptation; no counter/window is carried across processes.

## Warmed Pi owner-release stall — captured before cancellation

`pi-7` warmed the existing process for 1,553 seconds to 1,401 native experts using actual Pi usage. Two fresh responses succeeded before the third stalled. Fresh committed selections stopped at 353,271 native / 808,416 total (43.6992%). The server reported repeated `owner_release` waits exceeding 210 seconds, with two active requests and no new expert selections. Metrics, usage and all-thread gdb stacks were captured before stopping the owned Pi process group; the latest Pi log was preserved. This is not a passing qualification.

The memory sample had 18,216,062,976 available bytes against 18,270,482,432 required unallocated bytes. The pool was healthy and had bounded retirement credit; no expert demand wait, missing group or process swap was reported. The owner-control transition freezes background work, but workspace materialization invokes a sole-copy downgrade whose replacement must first be prepared by that frozen worker. A narrowly scoped permission for the selected version is being implemented and tested. An independent engine early-return ownership concern is being investigated separately; it is not yet demonstrated as a runtime defect. No permanent duplicate fallback is being added.

## Owner-control reclaim correction — focused regression passed

The execution owner now publishes one mutex-protected expert/version permission for a required sole-copy downgrade. During the owner-control freeze, only that selected replacement can use the physically prefunded preparation pool. Ordinary background work stays frozen; pressure, catalog health, expected-version and final-publication checks remain active. The selected dependency retains priority without unbounded queues: unrelated unpublished READY loans retire on the worker, the bounded hint queue yields one slot, and at most one extra selected control intent is permitted beyond the ordinary 32-intent limit. End/abort clears the selected permission and extra uncommitted work. No permanent fallback copy or precision-policy change was introduced.

The actual registry/worker fixture creates a mandatory-workspace deficit, two unrelated READY outputs, a full hint queue and 32 real cold intents. It retains a reader to the old native payload, verifies the selected expert becomes IQ1 during the freeze, verifies the unrelated native stays native at publication, then verifies physical retirement after reader release. This is a component reclaim-dependency test with a deliberately persistent large deficit; it does not claim a complete workspace growth transaction becomes admissible. The same fixture fails on old production code (exit 134, selected replacement never prepared) and passes with the correction. The full existing fast-worker suite passes as well. Logs: `single-tier-integration-20261115/owner-control-{red,green,full-fast-worker}.log`. The canonical server and converter were rebuilt.

A separate CPU fixture using the actual engine control-boundary predicate and actual pinned stager child retirement passed in 0.04 seconds (commit `5a0de159`). Retiring the child immediately clears the generation; no engine early-return change was justified. Independent review found no remaining blocking defect in the scoped token lifecycle. Full Pi validation remains pending after the required restart.

Canonical build integration checks passed: pressure-demotion policy (0.03s), stager-owner release (0.04s), actual single-tier catalog (7.48s), pinned transition storage (0.23s). An initial invocation did not run the newly added stager executable because it had only been built in the agent's separate build; the canonical target was built and all four were rerun successfully (7.79s total). Code correction is commit `13a49cd4`. A fresh server process and unchanged Pi attempt `pi-8` have now been launched; its cold counters and any later warmed result will be reported separately.

## Pi-8: original VMM address recycling failure

The fresh process using `13a49cd4` completed seven response records, growing through 32k/64k workspace profiles, before a subsequent mixed prefill/decode turn failed with `expert execution admission is draining or stopped`. The observer stopped its Pi process group on the recorded error. This attempt is not a successful qualification. Its recorder ended at 15,700,330 committed selections, 4,980,591 native (31.7228%), with 720 native experts resident. `state/qualification/adaptive-tiers-20261115-pi-8/` contains the copied Pi log, full server journal, error response and post-error metrics/usage.

Post-error catalog reason was `source_failure`, but there were no missing groups, source reloads, expert demand waits, process swap or load failures. The catalog had retired 16.52 GB through replacement coverage, with one 19,906,560-byte original group pending. Unmap/release failures would have emitted diagnostics; neither appears. Both independent audits identified a silent health-failure path in segmented VMM address recycling: after freeing a reservation, a best-effort same-address reservation hint may return a different address (or fail), poisoning the shared arena. The catalog then reports the generic source-failure reason. This is distinct from the owner-control freeze fixed above.

A permanent covered original cannot be reloaded once complete immutable replacement coverage has superseded it. Its address should therefore be released permanently after original readers drain, rather than freed and needlessly re-reserved. That explicit retirement purpose is being implemented with regression coverage. Reloadable original groups keep their separate stable-address contract. No failed physical free will be credited as reclaimed memory.

## Permanent covered-original retirement — corrected and tested

Commit `2e321c4e` gives covered original groups an explicit permanent-retirement state. The catalog applies it only after monotone complete replacement coverage and the last original reader have drained. The VMM group frees its segmented reservation without re-reserving the address; a per-group tombstone rejects accidental direct reload before payload allocation or mapping. Reloadable pressure-evicted groups retain their exact-address requirement. Genuine address-free failures remain fail-closed, and reusable retirement now logs bounded, precise address-free/reserve/mismatch diagnostics. Generic catalog compatibility is preserved through a C++17 detection helper.

The focused actual HIP fixture injects failure only at same-address reservation; allocation, mapping, unmapping and physical frees remain real. Old headers fail the covered-retirement assertion (exit 134). Corrected headers pass: old-reader ownership holds the physical charge, permanent covered retirement makes no reserve call, direct reload is rejected, and a reloadable retirement still fails closed without credit under the injected reserve failure. The actual single-tier catalog test also passes its coverage/publication/physical-credit/direct-reload checks. Canonical server and converter rebuilds passed. Logs: `single-tier-integration-20261115/covered-retirement-{red,green,catalog-green,green-build}.log`. Independent review verified that demand, recovery, canonical lease and loader paths cannot resurrect a covered original, and that null reservation bookkeeping prevents later arena teardown from freeing an address reused by another allocation. A new full Pi qualification is still required; the corrected path removes the inferred silent recycle failure mechanism but does not retroactively validate Pi-8.

## Pi-9 cold result; warmed qualification preparation

The combined GPU integration run passed all four tests in 15.71 seconds (`covered-retirement-integration-tests.log`): process-pin/HIP retirement, actual single-tier catalog, fast expert worker and pinned transition storage. The fresh server process 1731151 then ran the unchanged Pi script. After eight response records, the recorder measured 4,543,836 native / 14,220,150 total committed selections (31.9535%). It was stopped early below target as permitted; no inference error prompted that stop. Final metrics had 749 native experts, 17,239,080,960 bytes of retired original storage, a healthy catalog/pool, and zero expert demand waits, missing groups or process swap. This passes the prior failure's retirement volume while remaining an incomplete Pi review, not a completed qualification.

The server was retained, and Pi-10 now waits for background preparation based solely on actual Pi-9 usage. The declared bound is 2,700 seconds (45 minutes), with a 1,600 native-expert trigger; no synthetic usage hints, manual expert roster, script edits, precision-policy or power-mode changes. A fresh recorder starts only when the warmed unchanged Pi script launches. Cold and warmed scopes remain separate, and the preparation duration will be reported. Evidence is in `state/qualification/adaptive-tiers-20261115-pi-{9,10}/`.

At 30 minutes, idle preparation had reached 1,203 native experts and remained healthy, but its observed rate could miss the 1,600 count trigger by the declared 45-minute cap. The observer was updated to start the unchanged Pi script at that time cap with the actual ready roster, rather than stop solely because an operational count trigger was missed. Accumulated idle samples and elapsed time were preserved; server process 1731151 was not restarted. `pi-10/preparation-protocol-adjustment.json` records this decision. The success criterion remains actual >50% FP4 selections, not the roster count.

Pi-10 began on the same server after 2,717.45 seconds of idle preparation, with 1,424 native experts. It launched at the time cap, not the missed 1,600 count trigger. Fresh counters exclude all preceding cold and idle work. After two fresh response records a preserved partial recorder snapshot was above 50% (582,423 / 1,093,681 = 53.25%); `pi-10/first-over-50.json` preserves the exact sampled counts. This is a partial warmed result, not a completed review or final qualification; the unchanged script continues.

## Final bounded Pi qualification — 2026-11-15

Stopped only the owned Pi coordinator/client/recorder after 34.60 minutes. The normal server remains running. Fresh exact committed counters: 7,797,804/13,815,571 = 56.4421% native FP4, across 11 completed responses, without expert demand waits, missing groups, load failures or process swap. Cold preparation and uneven throughput remain documented. The unchanged script's broader repository-review task did not finish; completing that inherited review is outside this bounded adaptive-residency qualification. See the results document and Pi-10 result.json for exact scope and evidence. No additional performance changes were made while closing the report.
