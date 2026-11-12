# Workspace admission investigation

Status: investigation and sizing support only; live serving remains unqualified.
The pi coding test is red. Do not send a completion notification yet.

The failed first prompt had 5889 tokens and returned no generated token in 300
seconds. `/metrics` subsequently reported:

- Baseline demand waits: 55, totaling 294273844046 ns.
- Baseline demand-loaded bytes: 136499281920, 6857 groups.
- Baseline total groups: 7680; missing groups: 1002.
- Workspace capacity: 35403026432 bytes.
- Workspace physical: 6695911424 bytes.
- Workspace unallocated reservation: 28707115008 bytes.
- Host available: 37282598912 bytes; additional reserve: 28707115008 bytes.
- Process swap: zero. This is expert rereading, not process swap.

Thus nearly the whole failed request was waiting for expert data. The static
worst-case workspace promise prevents full expert residency even though the
small active prompt uses far less scratch. Weakening memory guards is unsafe:
a later large request really can need the previously reserved space.

## Fast sizing diagnostics

`ds41-workspace-probe` takes a prepared target GGUF, checkpoint SQLite catalog,
configured context, chunk ceiling, slot count and image-capable flag. An optional
history ceiling limits only temporary phase histories. Persistent cache owners
continue to cover the full configured context. The probe never loads model
payloads or executes a GPU kernel. Use the environment produced by
`ServerConfig.environment()` so metadata reflects production policies.

At configured context 460800, 1280 rows, four slots and image capability, the
unbounded prefill envelope contains 16530296832 native bytes, including a
14468841472-byte all-temporaries attention bound. Its exact attention arena is
7357878272 bytes. Host input/staging bound is 2438536192 bytes. All-temporaries
is intentionally conservative; changing it alone does not solve the policy.

The previous envelope builder also enumerated an entire hypothetical prefill
schedule solely to obtain persistent-owner sizes. Those persistent sizes are
now computed without that enumeration. All previously reported envelope fields
were byte-for-byte identical in the before/after real-model probe. A 1280-row
probe changed from about 5.54 to 2.56 seconds. Synthetic tests compare every
persistent field against the full schedule builder.

## Next implementation direction

Use an internal operating-history envelope, not a public context restriction.
The configured maximum context, canonical paged KV and persistent stager cache
remain unchanged. Both verifier and prefill scratch need a bound on *active*
history; clipping only prefill scratch still leaves a large verifier promise.
A small initial operating envelope must grow before any target operation can
exceed it, including restored prefixes, continued decode, image work and new
bulk prompts. Initial/warm size is an allocation policy, never an allowed
request-size whitelist or a silent fallback to row-at-a-time execution.

Required pieces:

1. Add a history ceiling to metadata sizing of temporary prefill and verifier
   owners while retaining configured-capacity persistent/cache descriptors.
   The prefill request/probe support exists; verifier/runtime integration does
   not yet exist. Current production callers use the original full-context
   default, so the smaller probe does not authorize runtime allocations.
2. Admit an operating workspace from these actual owner bounds. Keep a complete
   maximum kernel-pool allowance initially if needed to avoid rebinding a live
   pool when history grows.
3. Add an owner-thread growth transaction: reserve the pending delta in shared
   memory accounting, freeze competing baseline/optional growth, reclaim cold
   baseline groups asynchronously only when fresh host/cgroup headroom cannot
   cover the delta, and increase the bank ceiling only after a fresh admission
   check. Inference may wait in this uncommon growth case; ordinary resident
   expert execution must not block on NVMe.
4. Gate all prompt/decode operations before they exceed admitted history. A
   waiting operation yields to the scheduler rather than returning success,
   silently changing execution paths or rejecting the request. Existing jobs
   and prefix-cache state must remain valid.
5. Shrink/recover after oversized work is retired, subject to actual live bank
   tickets and graph fences. Do not leave worst-case cold-prefill scratch
   reserved forever after a large request. Existing explicit prefill/decode
   phase handoff can be generalized only with its physical retirement fences;
   a phase label alone is not memory credit.
6. Test randomized growth/shrink/pressure/cancellation interleavings on CPU,
   then real service requests and the three-turn pi coding test. Check useful
   decode TPS and wall time, disk bytes and memory admission metrics. Do not
   call the current workspace-geometry fix a throughput qualification.

Do not reduce the user's 460800-token/four-slot configuration, disable images,
reduce required quality, remove host reserves, loosen the TPS test or permit
unadmitted allocations to obtain a passing small-client result.

### Further verified sizing and implementation notes

The probe now uses the actual prepared DSpark capture-layer metadata. At the same
configured 460800-token/four-slot capacity, 8k active history needs 1590665216
bytes of verifier ownership versus 4253794304 at full active history. The kernel
pool requirements were identical at both horizons (prefill415629312, verifier5017600).
See `working-envelope-curve.json`. This supports retaining the full kernel pool
while making graph/host scratch admission follow active history. Metadata-only
native tests pass. Runtime callers still use full-history defaults.

Important existing machinery to reuse rather than invent another broker:
`AdaptiveMixedRegistry::begin_optional_owner_control_transition(delta)`,
`mtp_transition_quiescent()`, `prepare_optional_materialization()` and
`finish_optional_owner_control_transition()` already publish a future reserve,
drain maintenance/foreground owners, retire optional upgrades first and reclaim
baseline only against an actual remaining physical deficit. They are used by
vision allocation. A workspace growth transaction can reserve the delta through
this gate, then resize the bank, then finish the future reservation. The existing
16GiB per-transition ceiling can be respected by growing in bounded increments.
Existing transition epochs discard stale memory samples. Do not bypass this
machinery with raw MemAvailable-based allocation or direct baseline eviction.

Bank resizing needs a checked API that preserves every live ticket and refuses
shrinking below `used`; growth requires newly admitted physical headroom. The
bank ceiling should change only while the execution-owner transition is drained.
Keep `w_.admitted_workspace_capacity` synchronized with the bank.

The generic explicit phase handoff in DeepSeek4SeqEngine::step (currently named
`admitted_cohort_phase_handoff`) retires gathered runtime before prefill, waits
for stager children and retires prefill runtime before decode. It can support
normal operating-history profiles as well, but the credit must be justified by
those same physical fences. Reusing its min(prefill_native, verifier) exclusion
may be needed for full baseline residency with images and MTP on this machine.

Also audit concurrency=1: server_options.h currently selects paged attention
only when concurrency>1, and server_main.cpp uses the same count condition for
prefix-cache handling. A one-slot configured DS41 server must exercise the same
general admitted engine, not silently bypass it through the legacy monolithic
path. Tests need real one-slot coverage as well as randomized launcher flags.

Next concrete work is runtime integration: startup operating-history metadata,
checked bank growth using the existing owner transition, pre-operation history
gates including restored prefixes/decode, quiescent shrink/recovery, one-slot
path consistency. Then rerun pi. Avoid another full model restart until the
sizing/admission unit tests and integration compile checks pass.


### Updated invariant from the user's expert-churn requirement

The latest requirement is strict: serving must NEVER wait for an expert disk
load. Maintain a resident fallback for every expert. The earlier suggestion to
use baseline reclamation as the final workspace-growth escape hatch must not
be applied to the last resident fallback. Reuse the existing drained owner
transition for synchronization and optional-copy retirement, but protect the
minimum fallback floor. If workspace cannot grow with that floor intact,
reduce temporary work granularity where semantically valid or defer for memory;
do not create a fallback hole and then block on NVMe when routing hits it.
Engram reads and asynchronous higher-precision promotion are separate concerns.

The new `tools/qualify_expert_churn.py` launches a seeded test-only native FP4
copy eviction/reload policy, runs repeated real pi coding continuations for at
least 600 seconds with 17 TPS per-turn gates, samples fallback coverage and
expert disk-wait counters, and requires actual native routing, >=20 demotions,
loaded bytes and physical reclamation. The existing service fails its initial
resident-fallback precondition. Full positive qualification is still pending.


### Operating-history integration, November 12 (qualification pending)

The normal MTP startup profile now admits an 8k temporary-history working set
while retaining configured canonical KV and staging-cache capacity. Before
longer histories execute, the scheduler sizes the larger temporary owner,
retires incompatible graphs, and uses a drained registry transaction to admit
checked bank growth. It can select smaller legal text chunks when needed.
Idle shrink waits for active slots and escaped stager payloads to retire.
The existing fenced prefill/decode phase handoff provides the shared native
workspace credit; canonical KV and target feature tails remain intact.

Startup and physical re-admission now reject partial fallback coverage instead
of silently accepting an inference path dependent on expert disk reads.
Memory-pressure handling no longer requests baseline reclaim, and optional/MTP
materialization cannot reclaim the last resident fallback to make space.
The current four-slot, 460800-context, image-capable configuration initially
admitted the complete payload with 14.3 GiB workspace versus the old roughly
33 GiB promise. This is admission evidence, not yet a passing serving result.

Validation: server builds; 81 qualification-tool unit tests and 30 launcher
tests pass; native expert-churn policy, startup-workspace and bank tests pass.
The bank test includes 10,000 randomized capacity/ticket transitions. A real
pi coding qualification is waiting for this cold model load to finish.
Remaining qualifications include real coding TPS, the seeded ten-minute live
churn soak, workspace-history growth/shrink, and configuration/image regressions.
The special 401408 cohort and non-MTP profiles still use their prior full-history
workspace proofs; one-slot native paged routing also needs separate audit.

The first complete-residency boot reached MTP load but was rejected by the
legacy 4 GiB free-device heuristic (3.74 GiB free). That heuristic assumes
unaccounted graph allocations; the typed adaptive workspace instead admits
pinned host-mapped graphs separately. For an authenticated, unpoisoned provider
with pool/graph/receipt/platform coverage, the device check now retains the
smaller of the legacy reserve and the admitted kernel-pool plus opaque platform
reserve. Other paths retain the legacy rule. This does not alter the 8 GiB host
guard, bank capacity, physical admission checks, pinned-memory ownership, or
fallback coverage. A fresh dedicated churn boot is testing the resulting path.

### First live operating-history run

The full-fallback service served the first two real pi coding turns successfully
in 64.19 and 77.67 seconds. Turn one produced 441 output tokens at a pooled
21.08 decode TPS; both turns passed their 17 TPS gates and independent code tests.
The initial 5893-token prompt prefilled in 23.987 seconds. All 7680 fallback
groups remained resident; demand-loaded expert bytes and expert wait counters
remained zero. This is a substantial fix to the prior 300-second/no-output run,
but not a positive churn qualification: the unused workspace promise prevented
native promotions, and the first longer-history continuation exposed an admission
stall. The dedicated server was stopped, retaining failed-run evidence.

Two follow-up corrections are under live test: idle pressure may reduce the
legal text chunk tier to return unused workspace to the expert cache; and a
longer-history/smaller-row transition must release its old larger bank promise
BEFORE checking materialization room. Keeping the old promise while waiting to
admit a smaller new profile could otherwise wait forever with no optional owners
to reclaim. A native bank/materialization-deficit regression checks this ordering
without model weights or GPU work. The next full interactive churn run is pending.

The second live run has confirmed 8k -> 16k workspace growth at 512 rows,
complete fallback coverage, actual native routing, and more than 100 demotions
with zero expert disk waits. The full duration/TPS qualification is still running.
Native parser/launcher tests also now keep concurrency=1 on the admitted paged
engine and prefix-store protocol, rather than silently selecting the legacy
single-sequence path. Four-slot behavior is unchanged by that parser correction;
a dedicated one-slot live run has not yet been measured.

### Qualification complete

The second churn run passed 10 real coding turns over 637.87 seconds with
914 demotions, 23.053 pooled decode TPS (22.64–23.41 per turn), complete fallback
coverage, zero expert disk waits, zero loader failures and zero swap. Raw metrics
show actual native routing and 19.23 GB of asynchronous expert loading/reclamation.
The normal ds41-server service was restored with the unchanged user configuration.
The original pi command (`pi --model ds41 --provider local-ds41 -p 'say hi'`)
then returned `Hi!` in 21.40 seconds; fault injection was disabled and all fallback
coverage/wait/swap checks passed. See the November 12 evidence reports.
