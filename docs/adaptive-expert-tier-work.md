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
