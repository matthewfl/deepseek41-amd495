# Complete adaptive serving execution

Active objective (2026-10-20): implement the accepted complete design, including
server-owned idle expert requantization and quality evaluation against the released
DeepSeek reference, while preserving >=500 prefill and >=10 decode tokens/s at64K.
The previously qualified speed result is a baseline, not completion of this goal.

The authoritative detailed requirements remain `ADAPTIVE_RUNTIME_PLAN.md`. The
following table tracks integration work and required evidence without narrowing
that scope. A component pass never substitutes for a serving integration pass.

| Requirement | Current evidence / work | Completion evidence still needed |
| --- | --- | --- |
| All experts runnable without demand IO in ordinary serving | Compact baseline + async official FP4 upgrades qualified in native engine | Retain invariant with generated/requantized sidecars and concurrent streams |
| Actual-activation samples, bounded/pinned, no foreground stalls | Existing Python components; native kernel/journal integration in progress | Real native-server samples with expert IDs, routing weights, request cohorts, epochs, drops and physical admission |
| Idle evaluation against canonical official experts | Native worker implementation in progress | Held-out full weighted-FFN errors for incumbent/candidate/reference, including retained older cohort |
| Server-owned requantization | Existing Python codec is not the fast native codec; reuse GGML IQ2/Q2 quantizers | Candidate generated from official source during actual idle server, validated and published while old version remains usable |
| Versioned persistence and rollback | Component stores exist; native integration pending | Source/calibration/codec hashes, atomic crash-safe sidecars, restart reuse, invalidation and rollback exercised |
| Dynamic expert memory and severe pressure | Hot versions reclaim; compact baseline remains monolithic | Demonstrated physical baseline reclamation, frequency/recency policy, explicit degraded recovery; no ordinary disk-only misses |
| Fixed KV storage and continued requests | Native snapshot support exists, benchmark launcher disables reuse | Bounded non-swappable cache, actual HTTP continuation hit and suffix-only work despite expert upgrades |
| Native MTP speculation | Reserved 7.4GiB; not running in qualified engine | Official draft execution, verification/rollback, accepted-output accounting and mixed-version leases; no substitute DSpark checkpoint |
| Standard HTTP serving and cancellation | Lucebox HTTP exists; fast path single-owner | Required endpoints/options, readiness/metrics, bounded queues/output, 1/2/4-stream fairness and resource tests |
| Full-sequence fidelity | Saved upstream top256 teacher artifacts only; fresh full-logit reference export underway | Identical token prefixes, full KL/NLL/top1 and practical generated-answer checks, before/after adaptation and workload shifts |
| Precision fidelity | Native reference preserves official encodings; fast engine changes several paths | Inventory and justify every changed dtype/arithmetic/cache path, measure quality impact rather than assuming casting restores fidelity |
| Performance | Two fresh65553-token runs:513.51–520.29prefill /11.77–11.93decode | Requalify integrated design with sampling enabled, maintenance interrupted by foreground and bounded cache/memory |

## Parallel ownership

- Native activation capture and idle worker contract: `~/ds41-lucebox-maintenance`.
- Canonical-source quantization/evaluation/sidecar publication: `~/ds41-lucebox-quantization`.
- Physical baseline reclamation and pressure: `~/ds41-lucebox-reclaim`.
- Root integration, request lifecycle, cache and sequence quality: `~/ds41-lucebox-serving`
  plus this control/evidence repository.

All branch from preserved combined build provenance `bef607b`; the compiled fast
baseline remains immutable. GPU work shares `/home/llm-server/llm-lab/run/suite.lock`.
CPU/source work proceeds in parallel. Test relevant small operators first; full
requests remain bounded at600seconds. No automatic service startup.

## Reference interpretation

“Unquantized DeepSeek” means no **additional** quantization relative to the official
released checkpoint: official FP4 experts, FP8 components and BF16/F32 tensors are
already mixed precision. Do not imply an unavailable all-BF16 trained checkpoint
was used. The fresh reference exporter uses the official-encoding Python target
and records its revision and source identity; independent original-operator tests
and known remaining model-semantic differences must accompany that label.
Saved top256 teacher probabilities support limited coarsened comparisons, not
unreported full-vocabulary KL. Fresh full-logit references avoid that limitation.

Generated sequences need not be bitwise reproducible. Quality gates assess held-out
local errors, full-network distributions and practical answers. Expert-version
changes do not invalidate session KV by themselves. Exact kernel comparisons are
address/lifetime/arithmetic debugging tools, not a requirement to freeze precision.
