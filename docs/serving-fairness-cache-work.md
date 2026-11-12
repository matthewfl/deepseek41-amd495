# Serving fairness and persistent prefix-cache work

This is the active implementation and acceptance checklist for the November 12
request. The earlier single-conversation decode and expert-churn results do not
qualify this multi-client work.

## Required outcomes and evidence

1. **Thinking levels:** inspect DS4.1 prompt rendering and request parsing for
   Chat Completions, Responses and supported client dialects. Document supported
   levels and their actual model-facing effect. Test overrides, malformed values,
   emitted reasoning/content separation, and real requests.
2. **Fair scheduling:** four active slots must fairly serve 1–10 clients,
   including a decoder interrupted by a large arriving prefill, multiple prefills,
   queued long generations, cancellations, tool continuations and thinking modes.
   Record queue delay, TTFT, inter-token stalls and per-client progress. A passing
   aggregate TPS is insufficient. Include seeded randomized scenarios and real
   engine tests, not only mocked HTTP scheduling.
3. **Reusable RAM/disk KV:** configure idle lifetime (default 24 hours, support
   8 hours), release idle cache memory for active sessions/experts, asynchronously
   spill and restore validated DS41 KV/state, and share prefix chunks (target 512
   tokens). Different suffixes must reuse a matching prefix. Cache loss/corruption
   may cause safe recomputation; never restore mismatched model/layout state.
   Disk must be bounded/expired and must not block unrelated active decoding.
   Verify RAM hits, disk hits after eviction/restart, prefix sharing, expiry,
   cancellation, corruption and memory-pressure behavior. Existing legacy snapshot
   serialization does not yet prove support for the adaptive paged engine.
4. **Capture error:** reproduce and fix `adaptive prefill capture requires one
   fenced preferred-version layer slice`, preserving version leases, journal
   correctness and numerical behavior. Include small synthetic boundary tests
   and a real cached continuation.
5. **Clean branches:** retain useful experiments on develop; produce a clean
   server-focused master, clean obsolete worktrees/branches safely, preserve
   existing work/evidence, validate both resulting branches and commit changes.
6. **Completion:** audit every item against current evidence; notify only once
   the complete requested work is done using ~/notify-matthew.sh.

## Initial evidence

The live service has four slots and the configured 460800-token capacity.
The launcher unconditionally passes `--disk-prefix-cache off`. Its native parser
also only accepts off. The adaptive prefix store retains a small bounded set of
RAM checkpoints and does not expose the legacy backend snapshot-slot protocol
used by the existing disk cache. This needs an actual paged-cache integration.

Bulk prefill currently uses an exclusive phase handoff, retiring gathered graphs
and deferring all decoders until the staged prompt completes. Therefore even FIFO
admission cannot guarantee decode fairness during a large prefill. Required work
includes bounded execution quanta and owner/workspace scheduling, not just queue
ordering. Likewise 10 long-running clients require admission/active-slot fairness
rather than waiting indefinitely for the same four generations to finish.

The journal reproduces the capture failure on request resp_0000000000000022:
34532 prompt tokens, 34115 restored, 416 bulk tokens, 128-row chunks, one existing
decoder. Position 34115 is 3 modulo the 64-token numerical grid. An internal
chunk can end 3 rows after a causal-cone cutoff. The grouped capture path rejects
1–5 effective rows, even though the outer chunk was >=6. Candidate fixes must
preserve valid HC inputs, absolute coordinates, version leases and exact journal
ranges; simply removing the guard is insufficient.

Thinking support exists in request parsing and DS4.1 rendering, but mappings and
real multi-client behavior still need verification. Current DS4.1 renderer maps
low/high/max to numeric model budgets and supports numeric budgets internally.

## Capture correction in progress

Adaptive bulk capture now retains up to five extra rows when a causal slice
would otherwise have fewer than the six rows its grouped operator requires.
All original coordinates/required rows remain intact. The metadata sizing path
and cohort execution use the same slice rule. The lease/journal guard remains
strict. CPU tests sweep position residues/chunk sizes and verify that added HC
inputs lie in the prior layer's computed region, including the exact reported
34115/128/34531 case. A small GPU fixture reproduces thin slices using 129-row
chunks and passes retained-state and next-token numerical checks. A real cached
continuation at the reported geometry still needs qualification after restart.
The other feature/fairness/cache/merge requirements remain open.

Request history metrics also incorrectly label adaptive prefix restores as
cache_hit=false. Correct metrics are required for the new RAM/disk cache tests.

## Thinking and metrics unit verification

The real request-resolution helper and DS41 renderer now have CPU tests for
low=50, high=75 and max=100, using both reasoning_effort and reasoning.effort,
plus none and explicit thinking.budget_tokens. The installed pi model already
advertises reasoning=true; live thinking/content tests remain to be done.
The real HTTP completion-cache lifecycle test now verifies /metrics marks a cold
request as cache_hit=false and its restored continuation as cache_hit=true.
Scheduler perf records previously forgot to copy that flag from timing metadata;
the correction passes the HTTP regression.

## Physical KV allocation requirement

The configured approximately 450k-token context is an upper bound, not a request
to physically allocate that capacity for every sequence at startup. Typical
conversations are 50–100k tokens. Both canonical paged KV and temporary prefill
state must grow with observed history in bounded increments. Reserving address
space is acceptable; committing and pinning the full maximum upfront is not.

Growth must preserve existing KV and continuation state without recomputing the
prefix. Reallocation must safely retire or rebind graphs that reference old
storage. Spilling or evicting idle cache entries must release actual physical
memory for experts and other sessions, rather than merely freeing logical slots
in a permanently allocated maximum-sized buffer. Active inference memory stays
resident; cold cache transport remains asynchronous. Tests must cover growth
across allocation boundaries, prefix reuse after growth, and physical memory
reclamation and restore. These are acceptance criteria, not completed features.

## Additional component checks

Request validation tests now cover native numeric DS41 thinking budgets 1–100,
nullable optional fields, boolean thinking controls, malformed levels, negative
and overflowing budgets. Invalid values are rejected instead of silently using
a different thinking level. The HTTP lifecycle executable passes these checks.

Temporary chronological prefill storage now uses its admitted history horizon
rather than the configured context maximum. The owner-sizing regression passes
and verifies the smaller physical cache allocation. Admission retains private
KV, selection and transport owners across a future decode yield; only graph
arenas may share phase capacity. This is preparation for fair interleaving, not
evidence that fair interleaving or dynamic canonical KV is complete.

## KV growth and prefill suspension component evidence

The page allocator can now grow/shrink its capacity without changing pool
identity, live page IDs, prefix leases or sequence handles. Shrink refuses to
remove any referenced page, including private reservations and rollback pages.
The prefix-page and concurrent-slot CPU tests pass.

A fenced physical KV resize helper migrates raw, compressed, index and compressor
planes to a replacement backend buffer, preserves Engram history and the original
pool object, and retires gathered graphs before replacing tensor addresses.
Its synthetic HIP test passes repeated growth/shrink with byte-exact payloads
and live shared prefixes. This reallocation needs temporary headroom for both
buffers; it is not yet wired into automatic serving admission or reclamation.
External graph borrowers must also be retired by that integration.

The stager now exposes a layer-boundary graph suspension method which retains
its private KV, HC, selection store and provenance journals. Both thin (129-row)
and aligned cone fixtures pass when graph scratch is retired between layers;
continued logits remain within their existing numerical gates. This verifies
resumption after retirement, not yet actual prefill/decode interleaving. Evidence:
`docs/evidence/serving-fairness-cache-20261112/kv/`.

## First live fair-serving qualification

The normal adaptive profile now alternates one bounded prefill-layer slice with
a decode quantum when existing decoders are present. Each handoff retires graph
scratch and preserves the stager's private state. The legacy packed-cohort
profile still needs its separate overlap ownership proof; this does not claim
that every prefill topology or queued-client preemption is implemented.

`tools/qualify_fair_serving.py` starts an anchor decoder, then releases seeded
new clients after its first real payload. One newcomer has a longer prompt. It
records every generated-payload timestamp, excludes SSE heartbeats, fails on
missing completion or excessive per-client output gaps, and requires observed
anchor progress during a newcomer's queue/prefill interval. Unit tests verify
that aggregate completion and heartbeats cannot hide starvation.

Live configuration: four slots, context 460800, vision and MTP retained, balanced
hardware mode, native activation precision. The initial text scenarios passed:

| Clients | Largest output-event gap | Longest first-output wait |
| --- | ---: | ---: |
| 1 | 0.224 s | 3.65 s |
| 2 | 0.323 s | 15.11 s |
| 4 | 0.428 s | 23.88 s |
| 6 | 0.477 s | 37.33 s |
| 10 | 0.506 s | 60.95 s |

These are short-output, seeded staggered text scenarios, not proof of fairness
for arbitrarily long generations, coding tools or persistent disk caches. First
output latency remains substantial. Raw reports are under
`docs/evidence/serving-fairness-cache-20261112/live/`. Both Chat Completions and
Responses also returned HTTP 400 for invalid thinking efforts in live checks;
`/props` advertises numeric budgets 1–100 and supported aliases.

Canonical KV now starts at the operating history instead of maximum configured
context; admission and decode can grow physical backing geometrically, preserving
live page IDs. A larger live growth test is still running. Idle tail trimming
has been added and builds, but is not in the currently running qualification
binary yet. The workspace reservation still conservatively includes maximum
KV capacity: dynamically returning that reservation to optional experts remains
necessary, along with async spill/restore and TTL/chunked prefix transport.

The larger live test has now completed: a 38206-token prompt triggered growth
to 512 physical pages (230785024 tensor bytes) under the unchanged 14400-page
maximum. Both streams completed and the anchor made progress during prefill.
Its largest payload gap was 9.901 s, however: metadata sizing for the new 65536
history class ran on the serving thread for about ten seconds. This is a real
fairness latency defect despite narrowly passing the harness's 10 s gate.
Startup preparation now covers every geometric history class through the
configured maximum; its metadata-only full-range test and a live requalification
are pending. Avoid claiming that the gap is fixed until those checks pass.

The metadata-only real-checkpoint test now passes all 21 history/row profiles:
8192 through 460800 tokens, each at 512/256/128 rows. It loads descriptors only
and performs no model-weight load or numerical GPU execution. Kernel-pool bounds
remain constant within each row class. Evidence is `live/all-history-proofs.log`.
This check takes several minutes, so the corresponding startup preparation
increases cold-start time; it does not allocate maximum-context KV payloads.

Live valid-thinking requests also completed for none, low, max and native "37".
None emitted no reasoning channel; the enabled efforts emitted separate reasoning
and answer fields. Their 32-token cap is a protocol check, not a quality or effort
strength benchmark. Evidence is `live/thinking-controls.json`.

## Native disk transport component and remaining integration hazards

A canonical 512-token compressed-KV transport is implemented in
`deepseek4_paged_prefix.cpp`. It packs source planes in logical token order,
independent of physical page IDs; partial chunks zero everything beyond completed
compression groups. Restore remaps the same bytes into private destination pages.
CPU tests cover ratios 1/2, fragmented and remapped pages, 1/127/128/129/130/255/511/512
tokens, byte-exact round trips, zero tails, and rejection of malformed/aliased
destination maps before any mutation. The existing paged-prefix-state regression
also passes. This is a memory transport component, not enabled disk persistence.

The legacy DiskPrefixCache already normalizes the sequence-length dimension in
its layout fingerprint, so compact native snapshots can reuse that structure.
Its current implementation is not suitable to enable unchanged for DS41:

- save_async waits on the writer when queued host bytes exceed its bound.
- lookup touches an on-disk timestamp synchronously.
- layout learning creates directories on the caller thread.
- eviction/TTL removes files and budget checks query filesystem space under the
  shared cache mutex; writer publication also renames/syncs directories while
  holding that mutex.
- read_file allocates pageable CPU buffers; native transport needs admitted,
  pinned ownership and strict model-specific validation.

These operations must move off the inference owner and outside locks used by
lookup/enqueue. Queue saturation should decline optional persistence rather than
wait for NVMe. The adapter also needs native snapshot export/adoption, displaced
checkpoint ownership, valid rolling/MTP state, TTL configuration and chunk
manifest sharing. The server deliberately still launches with disk caching off
until those requirements are implemented and qualified.

## Large-prompt fairness correction verified

After preparing all geometric history classes at startup, the fresh 38208-token
request again triggered physical KV growth while an established decoder ran.
The anchor's maximum payload gap was 0.283 s (previously 9.901 s), passing the
stricter 2 s gate. Its first payload arrived at 3.641 s; the large request's first
payload arrived at 121.078 s and its subsequent largest gap was 0.150 s. Both
completed. The serving thread no longer performed multi-second allocation
metadata sizing in this scenario. Cold-start preparation took about ten minutes
including model loading and all 28 row/history profiles; startup cost remains a
limitation. Evidence: `live/prewarmed-physical-growth-38k.json`.

Disk writer backpressure now declines an optional save when its bounded host
queue is full, including a single oversized snapshot, instead of waiting for
the writer. A CPU test blocks the real writer on a FIFO and verifies a second
save returns promptly; it also verifies the oversized case and pending-byte
accounting. CTest passes in 0.04 s. `backpressure_skips` records those misses;
the compatibility wait counter remains zero. Evidence: `disk/backpressure-test.log`.
This fixes queue waiting only: the other filesystem/lock hazards listed above
and native snapshot integration remain open, so DS41 disk persistence is still
disabled.

## Disk filesystem work moved off the serving index

The cache worker now owns timestamp updates and deletion. Layout learning no
longer creates directories; the writer does that when it writes a file. Space
sampling runs at initialization and on the unlocked worker; inference-side
budget checks use the cached sample. Writer publication, directory sync and
temporary cleanup also execute outside the index mutex. Evicting an in-flight
write retains its pending-byte charge until the worker releases its payload.

The CPU cache test now deliberately blocks the real worker's free-space probe
and verifies concurrent lookup, stats and enqueue stay responsive. It verifies
byte-exact file restore, asynchronous timestamp persistence across a clean
restart, an eight-hour idle TTL, and 100 seeded mixed expiry/eviction/load/write
operations with disk and pending-byte bounds. The expanded test passes in 0.03 s;
this does not use model weights or GPU execution. Native DS41 snapshot export/
adoption, pinned read transport, automatic memory-pressure spill, and chunk
manifests are still pending. Disk persistence remains disabled in the DS41
launcher until that integration and live qualification are complete.

## Native snapshot codec and detached restore

`deepseek4_prefix_snapshot.{h,cpp}` defines a compact host snapshot containing
canonical 512-token KV chunks, bounded rolling state and an optional complete MTP
feature tail. The schema validates context position, dimensions, feature bounds,
tensor roster and an explicit geometry/type signature. F16 versus BF16 is rejected
even when byte widths match. Physical pool capacity is excluded from the signature
so growth/reallocation does not invalidate otherwise compatible state. Production
callers must supply admitted pinned storage; the codec does not allocate payload
RAM or perform filesystem I/O.

PagedKvPool can allocate an immutable detached prefix without claiming an active
sequence slot. The codec can materialize a validated host snapshot into these
pages; insufficient capacity returns BlocksExhausted for queued reclamation/growth
rather than declaring the checkpoint corrupt. Failed metadata allocation consumes
no pages. Rolling state/features remain in the snapshot until slot restore.

Three CPU tests pass in 0.12 s, including multi-chunk and partial-tail frames,
malformed metadata/type/roster rejection, detached ownership with all live slots
occupied, and a full write/read/materialization round trip through DiskPrefixCache
after clearing source KV. These tests use synthetic data and no model/GPU execution.
The server target also builds. Evidence: `disk/native-snapshot-tests.log`.

The remaining binding needs explicit backend snapshot export/adoption and displaced
checkpoint ownership, plus pinned read allocation and pressure-driven spill. Keep
layout-only descriptors distinct from SnapshotRef's readable payload contract; do
not advertise hollow snapshots as data. A completed checkpoint must retain valid
rolling state and MTP features, rather than treating arbitrary pruned prefill chunk
boundaries as resumable. Chunk manifest sharing, configuration and live restore/
fairness qualification remain required before enabling persistence.

## Admitted pinned reads and retryable allocation denial

Disk reads and pending-write copies now use a backend host-buffer allocation hook.
The adaptive DeepSeek backend books mandatory workspace before allocating a locked
mapping. Its reservation remains charged until successful unmap; allocation failure
returns the pending charge without inventing physical-free credit. Reader threads
use the published foreground ownership handle/provider rather than mutable model
weights or a driver stream that the execution owner may park.

Temporary allocation denial (nullptr or bad_alloc) preserves the valid disk entry
and reports a retry separately from corruption. The scheduler defers that request
for capacity while existing slots keep running. Temporary descriptor/open-resource
failures also preserve the file. File and context ownership now unwind safely on
allocation exceptions. The pending-write-copy path uses the same admission policy
rather than a hidden pageable clone.

The expanded cache test verifies denied reads and copies preserve the index, retry
after capacity returns, actual locked-buffer ownership, and mandatory-bank physical
charges before/after unmap. The HTTP lifecycle regression still passes. Both tests
complete in 1.35 s with no model loading or GPU numerical execution; the server
target builds. Evidence: `disk/pinned-read-tests.log`. This is not yet a live native
disk-cache qualification: backend snapshot export/adoption and displaced payloads,
chunk sharing, pressure-triggered spill and complete serving configuration remain
to be connected before the DS41 launcher enables persistence.

## Native resident checkpoint export

The backend now has an explicit independent host-copy hook. The DeepSeek paged
engine exports a resident checkpoint's immutable pages, frozen rolling state and
feature tail into the native snapshot codec, using admitted pinned descriptor and
payload owners. Copy failure from capacity pressure declines optional persistence
and retains resident inference state. Detach copies first and then releases the
checkpoint reference; other active page references remain valid. Paged snapshot
existence/position/free operations now address the engine's checkpoint map.

Readable SnapshotRef remains distinct from this export hook: the paged pool is
not advertised as a contiguous snapshot. The common copy-hook test verifies
independent data lifetime and locked-buffer retirement after the source is freed.
The cache and HTTP regressions pass in 1.35 s and the server builds. The native
engine export itself still needs qualification through the completed serving
adapter; this is not yet a live disk-persistence pass. Evidence:
`disk/native-export-tests.log`.

Next binding work must separate disk-transport capability from the legacy
`prefix_store_in_backend_snapshots` flag: that flag currently disables the generic
completion-prefix capture path, which DS41 still needs for coding continuations.
Layout-only descriptors need their own contract, not hollow SnapshotRefs. The
scheduler must claim/release displaced payloads for both prefill and completion
captures (including when persistence is off). Imported snapshots must validate,
wait for page capacity, materialize detached pages, restore pinned state/features
and release read transport before normal inference resumes. Pressure-triggered
spill and actual pool/reservation reclamation, shared chunk manifests, TTL/config
wiring, broader fairness scenarios and final branch cleanup/merges remain open.


### Native import and capacity retry ownership (2026-11-12)

Native prefix frames now import as independent pinned host state without taking
an active sequence slot. Admission restores canonical chunks into the new
request's reserved pages and restores rolling state and the complete MTP feature
tail. Incomplete feature tails are rejected before mutation. Layout descriptors
are separate from readable snapshot payloads; transient layout allocation failure
does not permanently disable persistence.

A disk-restored job now retains its staging frame across busy admission retries.
Success, terminal failure, disconnect, and shutdown release it. The real HTTP
scheduler regression test prewrites a checkpoint, injects a busy admission, then
requires two admission attempts, exactly one adoption, a successful prefix restore,
and exactly one release. The three CPU suites (paged-prefix-state,
disk-cache-backpressure, http-lifecycle) passed in 2.64 seconds. No full model
reload or GPU benchmark was needed for these ownership checks.

Native disk caching is still not enabled in the running service. Displaced
checkpoint export, cold-pressure spill, shared chunk manifests, and end-to-end
live persistence qualification remain outstanding; these tests do not establish
completion of those features or the broader fairness goal.


### Replaced-checkpoint lifetime (2026-11-12)

A native capture now retains the incumbent checkpoint separately until the
scheduler claims it. This allows export of the evicted state after publishing its
replacement. The displaced-map allocation happens before replacing the incumbent;
a failed allocation therefore leaves the incumbent unchanged. Repeated capture
without claiming a previous displaced payload is an explicit protocol error.

With persistence disabled, both normal-prefill and completion capture paths
release the displaced payload without allocating or copying a host transport.
The completion HTTP regression checks that the release hook is called. With disk
transport enabled for a supported engine, the normal capture path takes the host
transport before resolving policy metadata, so exceptions cannot retain hidden
native page references. Native engine destruction also releases pending payloads
while the backend is still alive.

The full server and affected CPU tests build successfully. The same three CPU
suites pass in 2.59 seconds. Native GPU replacement/export still needs live
qualification; native completion eviction persistence is not wired yet. Disk
caching remains disabled in the live service pending those remaining pieces.


### Completion spill integration and retention configuration (2026-11-12)

Disk transport capability is now independent of the legacy backend-slot flag.
This permits native paged transport while preserving engine-owned completion
captures. Prefill and completion evictions share one spill/ownership path;
completed checkpoints retain exact consumed token keys and tool-replay metadata.

A new CPU HTTP regression uses a backend with no readable SnapshotRef. Five
independent conversations overflow two RAM cache slots, spilling their completed
checkpoints. After restarting the real HTTP server, an eight-token continuation
restores seven consumed tokens and prefills only one new token. It also captures
the new completed prefix, checking that disk capability does not disable this
feature. The existing busy-retry regression remains enabled.

The launcher now accepts [cache] directory, ttl_hours, and disk_budget_mb, with
validated native CLI transport. Empty directory leaves persistence off; retention
defaults to 24 hours and supports 8 hours or 0 for no expiry. Four affected CPU
suites pass in 3.13 seconds; all 31 launcher configuration tests pass. Full server
build succeeds. Live native-model disk qualification is the next step; these
model-free tests are not numerical evidence for native GPU export/restore.


### Capacity and kernel-pressure spill, native seed evidence (2026-11-12)

Native admission/decode no longer erase cached checkpoint payloads behind the
scheduler's index. A failed capacity reservation requests policy reclamation;
the scheduler selects a cold entry, queues optional persistence, and releases its
payload. The current restore source and in-flight reservation destinations and
credits are excluded. Protected shared heads are considered after ordinary
entries. Dropping a checkpoint while idle can shrink physical KV storage if its
page high-water mark becomes reclaimable; active pages remain pinned. This does
not yet solve conservative maximum-sized execution budget reservations or
physical pool fragmentation.

The scheduler also checks the native registry's published Linux-pressure sample
at bounded intervals. Fresh real pressure can spill idle KV even without an
incoming request. Reservation-only shortfalls, recovery-only signals, missing
samples, and samples older than two seconds do not trigger this policy. No
pressure-file reads occur on inference paths. An idle worker with retained KV
wakes periodically even when the backend has no expert maintenance worker.

The real HTTP fixture now injects a capacity wait and confirms a payload was
reclaimed before the next admission; it also injects host pressure while idle,
requires the RAM cache to drain, restarts, and restores a completed prefix from
disk. Dedicated policy tests protect active reservation credits and distinguish
physical pressure from future-reservation headroom. All six affected CPU suites
pass in 4.69 seconds; 31 launcher tests and two qualification-assessment tests
pass. The full native server builds.

`tools/qualify_native_cache.py` seeds ten independent real conversations and can
then require measured disk loads for restarted continuations. Its assessment
rejects RAM-only hits. Native seeding passed for ten 2048-token prompts with
32-token outputs (about 10–14 seconds each). Before shutdown, 12 native frames
occupied approximately 235 MiB in state/kv-cache; eight checkpoints remained in
RAM. Artifacts are under docs/evidence/serving-fairness-cache-20261112/native-disk.
The service is configured with that private cache directory and a 24-hour TTL.
Cold native restore qualification is still pending; no completion claim follows
from successful writes alone.


### Temporary adoption admission denial (2026-11-12)

Disk reads already preserved valid files on temporary pinned-buffer admission
failure. Adoption could still throw when allocating native prefix metadata on
the execution owner. `try_adopt` now preserves the caller's frame and reports a
retry on `bad_alloc`; the scheduler keeps that completed read across deferral
instead of losing the request, falling through to cold prefill, or rereading NVMe.
The compatibility by-value adopt wrapper retains its existing ownership API.

The HTTP regression now injects both an adoption allocation failure and a later
busy sequence admission. It requires identical frame-context identity across
adoption retries, exactly one successful adoption, two sequence admission
attempts, and exactly one final release. The disk-cache and HTTP CPU suites pass
in 5.54 seconds, and the full server builds.

The native cold-restore qualification is running after a deliberate restart
(service PID 1199302; watcher session 36635 at the time recorded). Successful
writes alone are not a restore pass. Additional remaining checks include shared
prefix behavior across independent clients, the full 1–10-client scenario matrix,
long coding/tool continuations and the reported capture geometry. Disk idle TTL
is implemented; RAM checkpoint expiry still needs to follow the configured
retention as well. Conservative execution reservations and physical pool
fragmentation remain limits. Final repository cleanup and develop/master merges
must follow qualification, not precede it.


### Native cold restore passed; RAM retention implemented (2026-11-12)

After restart, old, middle, and newest seeded conversations each restored a
2079-token completed checkpoint from disk and prefilling covered only an
11-token suffix. The three concurrent continuations took 7.10–8.05 seconds wall
time. Native disk counters advanced from zero to three loads, with zero load
failures, deferred allocations, or blocked enqueues. The startup scanner found
20 frames (391.3 MB) and the log confirmed actual disk reads for all three.
The pool subsequently shrank to 64 physical pages (47,284,224 bytes), with a
58-page retained floor. Artifact: native-disk/cold-restore-result.json under the
existing evidence directory. This establishes real native restore, not just
successful frame writes.

The retention setting now covers idle RAM checkpoints too. Commit and actual
restore hits refresh the monotonic timestamp; candidate probes do not. Expired
entries are ignored by lookup, then the scheduler removes their metadata and
engine payloads without persisting them with a fresh lifetime. Reservation
incumbents and credited entries survive until the reservation releases them.
Zero TTL disables expiry. The launcher passes TTL even when disk is off, and
/props exposes RAM retention explicitly.

Tests use a fake clock to exercise eight-hour expiry, real-hit refresh,
probe-only non-refresh, protected heads, active reservations, and disabled TTL.
The HTTP regression expires retained state while idle and verifies the engine's
payload map is actually empty. All six affected CPU suites pass in 6.21 seconds;
all 31 launcher tests pass. The full server builds. These latest RAM-TTL and
adoption-retry changes are built but not in the currently running service
(PID1199302 runs the earlier kernel-pressure/disk-transport commit).

The all-client-counts live fairness matrix is running (session37605), covering
every count from one through ten with persistence enabled. Further live coding,
shared-prefix and capture-regression checks, followed by cleanup and merges,
remain before goal completion.


### Public cache defaults and broader regression run (2026-11-12)

Following the native cold-restore pass, the public TOML launcher defaults to
adaptive.state/kv-cache with a 24-hour TTL. Explicit directory="" keeps disk off;
RAM reuse and TTL remain enabled. Custom adaptive.state automatically relocates
the default cache. The launcher uses a private umask for new prepared and
conversation state. README and configuration documentation describe dynamic KV,
checkpoint boundaries, pressure-driven spill, expiry, and present limits.

The full set of 276 model-free Python unit tests passes, with 15 optional cases
skipped. The first ad-hoc invocation used stdin as __main__ and omitted the
DS41_SERVER environment expected by CLI tests; that invocation was invalid for
spawn-based tests. Rerunning with python -m unittest and the built native server
path passed without weakening assertions or changing runtime code.

The live fairness matrix has passed counts one through nine so far. A serialized
qualification pipeline (session65980) waits for all ten, then runs the real pi
coding test with its existing 17 TPS gate and an uncached/continued capture check
whose expected restored position is34115. No competing API benchmark is launched
while the current matrix is active.


### Full scenario matrix, coding and exact restore position passed; shared-head bug found (2026-11-12)

Every client count1–10 passed with persistence enabled:55 completed requests,
96 outputs each. Maximum per-client inter-payload gaps ranged0.281–0.584 seconds;
worst first-payload wait was91.31 seconds at10 clients. That wait includes queue
and prefill time, not decode starvation. The gate was2 seconds for real payload
gaps and300 seconds per scenario; heartbeats and role-only events do not count.

The real pi coding test passed three consecutive file-edit/test tasks at
22.508,22.639 and22.312 decode TPS, with its existing17 TPS and cached bulk-suffix
guards. An uncached34084-token prompt with32 outputs then produced the exact
34115-token checkpoint. Its continuation restored34115 successfully. Artifacts
are in state/qualification/serving-fairness-20261112. scripts/check.sh passed all
119 CPU tests before the subsequent shared-page guard change.

A separate cross-conversation system-head test correctly restored the same
2450-token prefix into two active slots, but execution failed. The gathered graph
still rejected every cross-slot physical-page alias, including immutable history.
The guard now builds the complete writer set before validating readers. Shared
read-only pages are allowed only at the same logical coordinates; every written
page remains exclusive to its slot. A reader aliasing another slot's writer is
rejected regardless of lane order. Other range and chronological-lane checks stay
in place. The same two control arrays are used, without increasing asymptotic
memory or changing arithmetic.

New CPU cases reproduce the2450-token maps and cover writable-tail collisions,
reader/writer order, misaligned logical aliases, consecutive verifier rows,
inactive padding and1000 randomized two-to-four-slot prefix maps. The alias,
prefix-boundary and HTTP suites pass in6.14 seconds. Full server build succeeds.
The shared-head native test is NOT yet a pass; it must be rerun with the new
binary before cleanup/merge completion.


### Permanent live shared-head regression (2026-11-12)

The native-cache qualification tool now has a shared-prefix phase. A fresh nonce
prevents prior disk frames from satisfying the setup. Two different questions
then start behind a barrier with the same system head. The gate requires the
same nontrivial cached prefix, observed simultaneous activity, and unchanged disk
load counters, so separate disk imports cannot masquerade as physical RAM page
sharing. It also works with disk disabled, provided operational counters remain
available. Assessment tests reject missing telemetry, different/absent heads,
non-overlap and disk-copy substitution.

Both cache and fairness assessment suites are registered in scripts/check.sh,
rather than relying on manually invoked tests. The new alias guard and both
Python suites pass in the CPU build (0.16 seconds total). The service is restarting
with the corrected native guard and all recent runtime changes (PID1206056).
Watcher session29255 will run the shared-prefix phase after readiness; the earlier
failed artifact is preserved separately. Final cleanup and merges still wait for
that result.


### Corrected shared-head native test passed (2026-11-12)

The rebuilt service passed the permanent shared-prefix phase. A fresh system head
was2473 tokens; the two overlapping questions restored that same RAM checkpoint,
prefilled10 and9 new tokens and completed in5.03 and4.79 seconds. Peak active
requests was2, and disk loads stayed0→0. The earlier failure remains preserved.
The new server includes the address guard, RAM TTL and adoption-retry changes.

All122 CPU tests pass in37.73 seconds. Functional validation is now complete for
the recorded acceptance scope. docs/serving-acceptance.md consolidates thinking,
fairness, native disk/RAM reuse, coding, capture, retention and limits. Remaining
goal work is repository presentation, preserving experiments before removing
unused branches/worktrees, and merging develop/master. No completion notification
has been sent.
