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

## Evidence from the current implementation

The completed Pi run used a fixed resident IQ2/Q2 baseline plus optional FP4
copies. IQ1 was a separate request-profile cache, not a fallback demotion.
The baseline catalog treats released baseline groups as missing and can reload
them; simply changing a descriptor cannot reclaim baseline memory safely.

Relevant boundaries:

- `expert_registry_fast.cpp`: existing official-source IQ1 preparation worker.
- `expert_registry_publication.cpp`: owner-stream descriptor publication and
  event/lease-protected retirement; currently retains preferred compact copies
  below native overlays and validates only native/full compact formats.
- `adaptive_mixed_registry.h`: prefill snapshots still require baseline group
  leases and full active prefill validation excludes IQ1.
- `baseline_catalog.h`: coverage currently means original VMM groups resident.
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
