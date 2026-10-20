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
| Actual-activation samples, bounded/pinned, no foreground stalls | Native journal/worker component fixtures pass; activation-content cohort dedup integrated | Real native-server samples with expert IDs, routing weights, request cohorts, epochs, drops and physical admission |
| Idle evaluation against canonical official experts | Canonical FP4 weighted-FFN evaluator and held-out gates integrated; CPU fixtures pass | Held-out full weighted-FFN errors for incumbent/candidate/reference, including retained older cohort |
| Server-owned requantization | Existing Python codec is not the fast native codec; reuse GGML IQ2/Q2 quantizers | Candidate generated from official source during actual idle server, validated and published while old version remains usable |
| Versioned persistence and rollback | Atomic source-bound sidecars and corruption fixtures pass; native restart discovery pending | Source/calibration/codec hashes, atomic crash-safe sidecars, restart reuse, invalidation and rollback exercised |
| Dynamic expert memory and severe pressure | VMM group-backed baseline integrated; small real physical refund/reload fixtures pass | Demonstrated physical baseline reclamation, frequency/recency policy, explicit degraded recovery; no ordinary disk-only misses |
| Fixed KV storage and continued requests | Opt-in resident-session alias and budgeted pinned snapshot allocator integrated; production loan wiring pending | Bounded non-swappable cache, actual HTTP continuation hit and suffix-only work despite expert upgrades |
| Native MTP speculation | Value-preserving native draft artifact generated (7.913GiB); mapped-placement component probes pass, native execution pending | Official draft execution, verification/rollback, accepted-output accounting and mixed-version leases; no substitute additionally quantized checkpoint |
| Standard HTTP serving and cancellation | Lucebox HTTP exists; fast path single-owner | Required endpoints/options, readiness/metrics, bounded queues/output, 1/2/4-stream fairness and resource tests |
| Full-sequence fidelity | Fresh official-encoding full-logit reference vs initial native engine measured; see ADAPTIVE_INITIAL_SEQUENCE_QUALITY.md | Identical token prefixes, full KL/NLL/top1 and practical generated-answer checks, before/after adaptation and workload shifts |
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

## Draft preparation checkpoint

The released `mtp.*` namespace is the official DSpark draft architecture, already
supported structurally by the native loader; DSpark is not a different speculative
model here. A new value-preserving draft artifact has been generated: FP4 experts
are bit-exactly repacked to MXFP4, source BF16/F32 controls are retained, and FP8 dense
values are expanded exactly to BF16 with a representability check. This expansion
adds memory:79tensor allocations total7.913GiB, so the old7.4GiB unexecuted reserve
must be updated beforeloading. It has NOTbeen loaded or executed. See
`records/adaptive-native-mtp-artifact.json`. Converter tests cover BF16 exactness,
existing GGML MXFP4 decoding and atomic no-overwrite/interruption publication.

## Current integration boundary

The native serving tree includes canonical-source quantization, activation-content
deduplication and the callback-based incumbent reader. A direct CPU read of a HIP
VMM pointer was disproven by a tiny GDB probe; canonical incumbent bytes must be
read through a validated source FD into the admitted pinned arena. This is idle
background IO, never an ordinary inference expert miss. Actual server wiring is
still being completed; no live end-to-end adaptation success is claimed.

Serving commit `e52b0b4` records integrated CPU codec/candidate/arena qualification
and the budgeted pinned snapshot helper. The helper measures exact declared
tensor storage, borrows a page-rounded workspace loan and retains that loan until
after physical munlock/unmap. A real buffer blocks workspace reacquisition. The
backend has not yet installed this allocator or released verified workspace
credit, so this does not establish bounded production prefix caching.

The previously reported 513–520 prefill /11.8–11.9 decode results belong to the
preserved baseline. Sampling, VMM baseline ownership, learned preferred weights,
actual MTP execution and the integrated lifecycle still require a fresh full build
and serving qualification. Do not transfer those measurements to the new source.

## First live native adaptation evidence

See `NATIVE_ADAPTATION_FIRST_LIVE_RESULTS.md`:44 successful HTTP requests,
two locally improved sampled experts persisted and published, bounded pinned
capacity respected, same-process artifact reuse and clean server shutdown.
This supersedes the earlier statement that no live cycle has run. Full-sequence
quality, process-restart reuse and integrated64K performance remain unqualified.
