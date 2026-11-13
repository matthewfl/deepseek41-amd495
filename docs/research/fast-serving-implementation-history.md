# Fast serving implementation history

Historical checkpoints follow in chronological order. Statements about missing
features describe the checkpoint when written, not current support. See
[the current profile guide](../fast-serving.md) for current behavior.

# Fast serving profiles

Implementation is in progress on `feature/fast-serving`. The public aliases
are not enabled yet. This document distinguishes the intended behavior from
implemented pieces and records the acceptance criteria.

## Intended behavior

One process serves `ds41`, `ds41-fast-1bit` and `ds41-fast-2bit`, sharing immutable
model weights, the expert artifact store, attention kernels, Engram access and
memory admission. The aliases express an immutable request policy, not separate
copies of the entire model.

`ds41` continues to use the best resident expert version and drive ordinary
usage-based higher-precision promotions. Fast traffic requests compact versions
and must not cause native FP4 promotions or distort the full model's promotion
statistics. Its compact preparation and usage still need their own accounting.

The precision limit is a *desired representation*, not permission to wait for
NVMe on every missing compact version or to drop an expert contribution. Until
a requested compact version is ready, execution uses an appropriate resident
fallback. Higher precision may also be used when sharing an invocation with a
full-model request is demonstrably cheaper. Selection always keeps immutable
payload ownership through completion and preserves all routed experts.

Activations and KV retain the existing standard types. Fast aliases do not
quantize attention or the draft model just because their expert weights are
compact. Different profiles have separate KV cache domains: identical prompt
text alone does not make differently computed activations interchangeable.

Speculative verification remains correct for the selected expert policy. Longer
proposal chains or permissive acceptance are separate, measured choices; more
proposals do not automatically improve committed-token throughput.

## Implemented foundation

- Typed model/profile mapping, desired expert precision, promotion eligibility
  and KV-domain compatibility in `common/serving_profile.h`.
- HTTP and sequence admission carry explicit execution policy independently
  of sampler settings. Until the backend qualifies a profile, all three HTTP
  API shapes reject its alias rather than silently executing the full model.
  The model-free HTTP lifecycle test passed with these guards.
- Sequence slots and gathered decode/MTP rows carry an explicit profile. Slot
  reuse resets it to full unless admission supplies another profile, and MTP
  transaction descriptors include it in their identity checks. The row wire
  layout is shared by C graph sizing, host upload and GPU consumers; it remains
  a trivial type suitable for GPU shared memory. Mixed-profile row and slot
  reuse regressions pass. All 128 CPU checks passed after these changes, and
  the native server compiled in the isolated `build/fast-server` directory.
  These checks do not establish that descriptor selection is implemented.
- The native registry now publishes separate full and compact descriptor banks
  in the same owner-stream transaction. The model loader allocates their GPU
  metadata alongside the existing graph tables. Full-bank pointers track the
  active roster; both compact banks initially track the resident preferred
  IQ2/Q2 payloads. IQ1 readiness/publication is still pending. The real GPU
  registry fixture verifies these bank contents across six promotion,
  pressure-demotion, replacement and cancellation scenarios (0.42 seconds).
  Descriptor metadata duplicates pointers, not expert weights. Resident graph
  leases now also retain preferred compact owners hidden behind native active
  versions; the CPU ownership regression verifies replacement-safe retention.
- The existing expert quantizer is being extended to encode/decode ggml IQ1_S
  from official FP4 source projections. The two-bit tier reuses the existing
  IQ2_XXS/IQ2_XXS/Q2_K expert versions unchanged.
- Tests compare packed bytes against the ggml codecs, check finite reconstruction
  and cancellation, and cover policy separation. All 128 CPU checks passed.
- A compact-only decode/verification FFN entrypoint reuses the existing IQ1_S
  and IQ2/Q2 GPU projection arithmetic, including IQ2 fallback routes. It avoids
  native FP4 dispatch for compact-only work. A model-free GPU fixture passed
  11 geometries/route layouts against the unfused projection/activation reference
  in 15.2 seconds. This is numerical qualification, not an end-to-end speed claim.
- A profiled numerical FFN entrypoint now maps each route to the request's
  descriptor bank on the GPU. IQ1 misses select preferred IQ2; full requests
  retain their active versions, sharing a compact bank ID only when all actual
  payload pointers match. It reuses the existing compact and native FP4
  arithmetic with caller-owned scratch and no file access or publication.
  Eight small random-weight GPU cases passed against independent per-route
  execution (12.60 seconds), including all three profiles, up to 72 routes,
  shared/expanded inputs, invalid profiles, padded rows and scratch guards.
  The numerical entrypoint is now available through an explicit profiled graph
  operator with graph-owned mapped-ID scratch. Model-free GPU checks execute
  that actual operator for one-, three- and five-token batches, compare outputs
  with independent route calls, and check that only full rows update promotion
  counters. The production engine still has not selected this operator.
- Bulk FFN now has an explicit IQ1 capability using the existing MMB IQ1_S
  decoder and WMMA tiles. Gate/up and down dispatch select IQ1 versus IQ2/Q2
  by descriptor format. Compact-only dispatch skips native input quantization
  and native FP4 kernels; tests require equal compact outputs with and without
  those native launches. Ordinary serving retains its existing policy. This
  qualifies bulk arithmetic, not request-level profile selection.
- A bank-aware bulk graph factory now maps original logical route IDs to
  ready profile descriptors in GPU-only scratch. It shares the decode selector,
  prefers ready IQ1 for the low tier, and otherwise uses IQ2 fallback. Tests
  exercise the deployed 384 logical / 1,152 physical descriptor geometry with
  different payloads per bank and an independent CPU selection oracle. The
  source router IDs remain unchanged. Production prefill scheduling and journal
  commit policy still need to select this factory.
- RAM prefix-cache entries and asynchronous disk cache keys now accept explicit
  profile domains. Tests save different snapshot contents for identical token
  sequences and verify isolated restores both before and after restart. Full
  model hash keys remain byte-compatible with existing cache files. Server
  native concurrent request-to-cache wiring now carries the profile through
  lookup, capture, eviction and asynchronous persistence. The native engine's
  expert-policy support is still pending.

The names are approximate precision tiers, as requested. IQ1_S uses 50 bytes
per 256 weights (1.5625 bits/weight including metadata). Existing gate/up IQ2_XXS
uses 66 bytes per 256 weights (2.0625 bits/weight); down Q2_K uses 84 bytes per
256 weights (2.625 bits/weight). No new exact-bit storage format is required.

The full runtime already uses a compact IQ2_XXS/IQ2_XXS/Q2_K expert baseline.
Consequently, the two-bit profile's speed opportunity includes avoiding FP4
promotions and cheaper decoding arithmetic, not a claimed universal halving of
weight traffic. Kernel measurements and end-to-end results must establish the
actual effect.

## Remaining integration and acceptance

1. Carry explicit per-request policy through HTTP admission and slot ownership;
   advertise exactly the supported aliases and preserve model names in replies.
2. Isolate RAM and persisted prefix-cache domains while preserving each alias's
   own continuation reuse. Never change tokens fed to the model as a cache-key
   workaround.
3. Add policy-specific ready expert descriptors, ownership and asynchronous
   compact preparation from authenticated source artifacts. Keep the main
   preferred/active roster and promotion statistics independent.
4. Connect Q1/Q2 execution for both bulk prefill and decode. Validate randomized
   small expert FFNs against decoded scalar/BLAS references before loading the
   full model. Include tails, mixed routes, ownership changes and cancellation.
5. Schedule concurrent profiles without publishing global precision changes
   into another request. Graph/cache identities and speculative transactions
   must reflect their execution policy.
6. Qualify HTTP streaming, thinking, tool calls and cached continuations for
   every alias, including concurrent full/fast traffic and expert churn.
7. Measure cold prefill, continuation prefill, decode and memory with controlled
   matched prompts. Assess simple summaries and instruction following, report
   quality loss honestly, and retain the full model's quality/performance checks.

Codec availability and passing CPU tests do not establish that these profiles
are serving, faster, or useful. Completion requires the native integrations and
measurements above.

## Native integration direction

The remaining native integration will keep the profile explicit per sequence and
per gathered row, so concurrent full/fast requests can share one continuous
batch. Expert descriptor banks will select active full-model versions, preferred
IQ2/Q2 versions, or ready IQ1 versions with compact fallback. The main registry's
active/preferred vectors remain authoritative for full serving; fast selection
must not rewrite them to change another request's behavior.

Expert execution receives profile-selected IDs/descriptors after routing. Usage
and calibration records retain the original expert IDs and the request profile,
so fast traffic can prepare compact payloads without driving native promotions.
Representations can share compute groups when their actual selected payloads
match. The compact worker uses authenticated checkpoint sources and existing
artifact/admission machinery; no expert file read belongs on the inference
thread. Profile metadata is request policy, not a history of expert precision
choices for each sequence.

Native wire/layout changes will be built in `build/fast-server`, keeping the
currently running full server's build and libraries separate until qualification.

## Current integration checkpoint

The explicit row wire has five 64-bit words, including profile; existing
four-word aggregate identity initializers default the new trailing word to full.
CPU qualification is recorded in
`state/qualification/fast-serving/profile-row-tests.log` (128/128, 50.63 seconds),
with focused slot/cohort/graph tests in `profile-row-focused-tests.log`.
Native compilation receipts are `native-profile-build.log` and
`native-profile-final-build.log`. The live service has not been switched to this
wire layout; do not mix this feature build's libraries with `build/server`.

The next integration is the policy-specific descriptor banks and their leases,
followed by asynchronous IQ1 preparation and promotion-isolated usage journals.
The full model's active/preferred roster must remain independent. The model
aliases remain unavailable until both prefill and decode actually honor policy.

The descriptor-bank checkpoint uses a fixed `[3*experts,6]` pointer table and
`[3*experts]` codec table per layer, while preserving the original full-model
tables. Logical route IDs and promotion journals still refer to original
experts. The new banks are not yet selected by serving graphs. Their additional
GPU metadata is `147*experts` bytes per layer, with the same amount of pinned
publication staging; there is no second set of expert weights. Initialization
and replacement publish complete tables before recording the existing
publication event. A descriptor view alone is explicitly not an ownership lease.

Receipts: `descriptor-bank-gpu-tests.log` (actual HIP registry, six scenarios),
`descriptor-bank-owner-tests.log` (alternate payload ownership), and
`descriptor-bank-build.log` / `descriptor-bank-final-build.log` (native build).
The GPU fixture was run while the idle full service was stopped; the service
was then restarted with its existing build. Fast aliases remain disabled.

The profile-aware numerical wrapper is
`ds41-mixed-kernels/native/ds41_profiled_ffn.cuh`. Its selected IDs are temporary
GPU scratch; original router IDs remain unchanged for accounting. It checks
actual pointer equality before coalescing a full-model compact version with a
fast request's preferred version. The fixture `check_profiled_ffn.cu` constructs
its expected bank IDs independently and compares numerical outputs against
separate existing per-route calls, including native FP4 routes. Raw receipts
are `profiled-kernel-build.log`, `profiled-kernel-gpu-tests.log` and
`profiled-kernel-detail.log` under the qualification directory.

Next: connect this selection to graph-owned scratch, preserve the existing full
journal's logical expert IDs, exclude fast observations from native promotion
statistics, and carry fast demand to asynchronous compact preparation. Keep
aliases disabled until bulk prefill, verification, continuation and concurrent
HTTP requests all execute their selected policy and pass qualification.

## Graph operator and observation isolation checkpoint

`ggml_ds41_profiled_ffn` uses the existing adaptive FFN operation with an explicit
logical expert count, three-bank descriptors, and required row identities. The
ordinary operator retains its existing grouped kernels. A shared C/C++ layout
function sizes the expanded inputs, route contributions and selected-ID scratch;
CPU graph-sizing checks cover ordinary batches and 8/12-row cohort shapes.
`AdaptiveFfnGraphBindings` can construct this explicit profile-aware operator.
Production graph selection, bulk prefill and engine admission are still pending.

The full-model observation helper now excludes compact profiles from both usage
counters and calibration samples. Valid compact rows still write cumulative
speculative journal images, unchanged from the previous row. The cohort merger
requires those images to be byte-identical, even when a row is rejected, and
merges only retained full-model observations. This does not yet provide compact
preparation-demand accounting; that must be independent of full-model promotion
policy. Padded controls leave both the journal and their optional image slots
untouched, preserving the existing contract.

Qualification:

- All 128 CPU checks passed in 56.09 seconds. The cohort merger checks 3,072
  combinations of full/mixed/all-fast traffic, sampling cadence and independent
  accepted prefixes, including corrupted fast-row rejection.
- The actual profiled graph FFN fixture passed in 13.01 seconds. It covers the
  previously qualified eight numerical cases and additionally executes graph
  dispatch, shared-output combination and logical promotion counters for small
  ordinary batches.
- The GPU journal fixture passed 12 configurations (four profile/padding mixes
  and three sampling cadences), each with two captured-graph replays and guarded
  image buffers, in 0.13 seconds. It verifies every valid cumulative image and
  confirms that all-fast work leaves the complete full-model journal unchanged.
- The combined GPU qualification took 13.14 seconds. Receipts are
  `profiled-op-final-gpu-tests.log`, `profiled-op-gpu-detail.log`,
  `profiled-op-cpu-tests.log` and `profiled-op-sizing-tests.log` under
  `state/qualification/fast-serving/`. The earlier failed run used an older
  journal-fixture binary before its rebuild finished; it is retained separately
  in `profiled-op-gpu-tests.log` and is superseded by the final qualified run.

The baseline-demand provider now recognizes profile descriptor addresses,
so an emergency-reclaimed baseline is restored before a banked operator uses
it. The GPU restoration fixture runs each of the three profiles first against
real VMM holes, before a canonical graph can hide the missing lookup. Each
profile restores the three routed groups and leaves the fourth group unloaded.
Its IQ1 profile uses the resident IQ2 fallback here; ready IQ1 ownership is not
covered by this fixture yet. The current banked lookup conservatively skips
baseline restoration only when both active and preferred versions own storage.
As ready IQ1 versions are added, propagate actual per-row selection into demand
admission to avoid loading a baseline unnecessarily when a selected compact
payload is already owned.

Complete bulk-prefill policy propagation, independent fast-demand accounting,
asynchronous IQ1 publication, mixed-profile serving and cache/continuation
qualification, then measure end-to-end throughput and basic summarization
quality. Fast aliases remain disabled.

## Emergency-demand and iteration checkpoint

The extended `check_expert_demand_graph.cpp` fixture passed on the GPU in
0.38 seconds. It covers profile-aware demand restoration as well as the existing
canonical/typed restoration, optional candidate cancellation, and speculation
ownership checks. Receipts are `profile-demand-build.log` and
`profile-demand-gpu-tests.log` under the qualification directory. This is an
emergency missing-weight test, not a claim that ordinary inference performs
foreground expert I/O or that the public aliases are enabled.

Repeated full recompiles were traced to a damaged Ninja dependency database
with inconsistent node IDs. The ignored build cache was saved and regenerated,
then a serialized dry run reported `ninja: no work to do` with no recovery
warning (`profile-demand-incremental-final-check.log`). Serialize subsequent
builds with `flock build/fast-server/.build.lock` and wait for the current build
handle to finish before starting tests or another build. The live full service
was restarted using its existing build after the short GPU test.

## Compact bulk-kernel checkpoint

The existing MMB implementation already contains a generic IQ1_S decoder. Bulk
execution now reuses that decoder for gate/up and down projections, rather than
introducing a new weight format or token-wise GEMV prefill fallback. An internal
operator policy admits ready IQ1 descriptors and optionally guarantees that all
selected experts are compact, allowing native FP8/FP4 work to be omitted.
Activations retain the bulk path's existing BF16 boundaries. Full serving's
policy defaults to zero and retains the established launches.

The differential fixture compares against separate existing per-token kernels
using the same packed weights. It covers all-IQ1, all-IQ2 and mixed IQ1/IQ2
experts, both compact-only and mixed-capable dispatch, and short routing tails.
Results from the compact-only and mixed-capable policies must compare equal.
Unknown policy bits are rejected by support validation; a codec not admitted by
the selected policy produces visible NaNs instead of consuming stale scratch.
The largest observed numerical NMSE against the per-token reference was
0.000314, within the existing 0.002 bulk-arithmetic screen. This measures
implementation arithmetic, not quantization quality against official weights.

Qualification passed:

- Existing bulk FP4/IQ2 regression: 0.34 seconds.
- IQ1/IQ2 bulk, 128 tokens: 8.16 seconds, including codec setup and reference work.
- IQ1/IQ2 bulk, seven-token tails: 8.36 seconds.
- CPU bulk-layout/default-policy check: passed.

Receipts under `state/qualification/fast-serving/` are
`bulk-compact-policy-gpu-tests.log`, `bulk-compact-policy-detail.log`,
`bulk-policy-cpu-tests.log` and `bulk-compact-policy-build.log`. A subsequent
serialized dry run reported no build work. The live service was restarted with
its existing build after GPU qualification.

These kernels still need per-request bank selection in staged/packed prefill,
profile-aware snapshot ownership and promotion-journal isolation at chunk
commit. Background IQ1 preparation/publication and native admission/HTTP
qualification are also unfinished. The aliases remain unavailable, and no
end-to-end throughput improvement is claimed from these small fixtures.

## Bank-aware bulk selection checkpoint

`ggml_ds41_bulk_profiled_ffn`, declared in the private bulk header, adds explicit
logical expert count and profile metadata to bulk graph construction. The
original factory retains its original workspace size and offsets. Profiled
workspaces append only the selected-ID array; all source descriptor tensors stay
stable and identifiable to the emergency-demand provider. Selection uses the
same small device helper as decode. It does not mutate router IDs, weights or
another request's preferred/active roster.

Three banks exceed the old tile-descriptor scan's 1,024-entry limit. Banked DS41
has 1,152 entries, so bulk dispatch now chooses a four-entries-per-thread scan
for tables above 1,024 entries, up to the existing 4,096-descriptor bound. The
ordinary scan remains unchanged. The GPU fixture uses 384 logical experts with
small replicated payloads and explicitly routes to physical ID 1,151, covering
both big tiles and seven-token tails without loading model weights.

All six targeted GPU checks passed in 49.52 seconds: ordinary bulk execution,
compact IQ1/IQ2 bulk and tails, bank-aware bulk and tails, and profiled decode.
The new bank tests independently choose native full, ready IQ1 or IQ2 fallback
payloads for the reference, while the tested operator receives distinct bank
contents. CPU checks validate profile metadata, exact graph workspace size and
invalid-count rejection. Raw receipts are `bulk-banks-gpu-tests.log`,
`bulk-banks-gpu-detail.log`, `bulk-banks-cpu-tests.log` and the
`bulk-banks-*-build.log` files in the qualification directory.

The homogeneous factory is complemented by a segmented factory that carries
up to four independent request profiles in graph metadata. Connecting these
factories to staged/packed prefill must preserve request policy, snapshot leases
and full-model journal isolation. Public aliases remain disabled pending that
integration, asynchronous compact preparation, HTTP/cache/continuation
qualification and end-to-end measurements.

## Mixed-profile numerical batching checkpoint

`ggml_ds41_bulk_segmented_ffn` encodes up to four cumulative segment endpoints
and serving profiles in the existing operator-parameter storage. Graph
construction copies the plan; it retains no pointer into caller metadata. The
plan validates increasing endpoints, complete token coverage and profile values.
It derives the IQ1/native capability flags from the actual profiles. There is
no new profile activation tensor, model copy or temporary global publication.

The GPU selector chooses each token's request profile before grouping expert
routes. Fast1 fallback and fast2 routes can therefore share the same preferred
payload ID, while full requests retain native versions when those are active.
The ordinary and homogeneous factories remain available. Model-free CPU checks
verify graph-metadata copying, workspace sizes and malformed-plan rejection.

Seven GPU bulk checks passed in 49.18 seconds. The new 384-expert segmented
checks cover full+fast1+fast2, fast1+fast2 without native work, and full+fast2
without IQ1 work, at both 128 and seven tokens. References choose source
payloads independently per segment and replicate the chosen payloads across
reference banks so a wrong selection cannot validate itself. The existing
ordinary, IQ1/IQ2 and homogeneous-bank regressions also passed. Receipts are
`bulk-segments-gpu-tests.log`, `bulk-segments-gpu-detail.log`,
`bulk-segments-cpu-tests.log` and `bulk-segments-build.log` in the qualification
directory. The live full service was restarted on its existing build.

Remaining critical path: connect the production packed/staged prefill builder
and chunk commits to these request profiles; prepare/publish bounded IQ1
versions asynchronously; connect native slot admission and verification graph
selection; then qualify real HTTP continuations, concurrent profiles and model
quality/throughput. End-to-end reports must include how often Fast1 actually
uses ready IQ1 versus its IQ2 fallback, alongside memory use and full-model
promotion-isolation evidence. Small numerical fixtures are not serving or
throughput completion evidence.

## Background IQ1 preparation

The registry now has a bounded demand queue for the existing IQ1_S encoder.
A hint performs no source I/O or GPU wait. The existing background worker loads
an authenticated official FP4/E8M0 expert, encodes its three projections, and
hands the result to the inference owner for descriptor publication. Until then,
Fast1 selects its resident IQ2/Q2 fallback. This reuses the existing codec rather
than introducing an exact one-bit format. Initial encoding uses uniform feature
importance; it is not yet calibrated to observed Fast1 activations.

The temporary source, packed output and encoder payload scratch all consume the
shared pinned expert budget. Source loading and payload destruction remain on
the worker. Full-model loads have queue priority. Optional IQ1 entries are
replaced by recency when preparation needs capacity and are evicted before full
native overlays under pressure. Descriptor updates restore the preferred IQ2
fallback before retiring IQ1 ownership. Invocation leases defer physical release;
multiple retirement references to the same storage do not deadlock each other.

IQ1 publication changes only its profile bank and profile epoch. Full active and
preferred versions, full-model version counters and promotion statistics remain
independent. MTP/optional-resource transitions also account for an in-flight IQ1
physical load before materializing another resource. Preparation is cancelled at
encoder checkpoints when pressure, shutdown or full-model work takes priority.
Source I/O already in progress finishes on the worker before cancellation unwinds.

The model-free worker fixture covers blocked source loading with progressing
owner boundaries, exact packed bytes against the existing encoder, bounded-cache
replacement, independent full-model upgrades, pressure eviction with a retained
invocation lease, and cancellation of an unpublished load. This does not yet
prove HTTP serving or throughput. Production routing still needs to provide
Fast1 demand hints, and request-profile integration and end-to-end qualification
remain required before enabling the aliases.

Qualification: the worker fixture and existing native-replacement and emergency
expert-demand regressions passed together in 8.01 seconds. Receipts are
`state/qualification/fast-serving/fast-worker-tests.log` and
`fast-worker-build.log`. The full service was restarted on its existing build.

## Verification graph profile selection

The production paged-cohort verification builder now selects the three-bank
FFN operator for each invocation containing a fast row. It obtains policy from
the authenticated cohort manifest. Full-only row ranges retain the existing
operator and descriptor tables. The graph cache key includes each sequence's
profile, preventing reuse of a full-only graph after an alias change with the
same shapes and storage addresses. Both graph sizing and materialization use
the same selection helper.

The metadata test covers every nonempty contiguous row range of a three-request
full/Fast1/Fast2 cohort, compares operator parameters against direct constructors,
and rejects missing banks and out-of-range slices. It passed in 0.03 seconds.
The existing full-cohort graph, profiled numerical FFN and profiled journal GPU
checks passed together in 14.00 seconds; see
`state/qualification/fast-serving/cohort-profile-binding-gpu-tests.log`.
The server and fixtures built successfully; the live full service was restarted
on its existing build. These checks cover the selector metadata, existing full
production graph and numerical operators separately; mixed-profile production
execution and HTTP serving still require end-to-end qualification.

Bulk packed/staged prefill, single-sequence verification outside the cohort
path, Fast1 demand submission and native request admission remain the critical
integration work. Public fast aliases remain disabled until those paths and
quality/throughput checks are complete.

## Packed prefill graph profiles and journal isolation

The packed graph composer accepts one immutable serving profile per request and
builds a segmented bulk FFN when profile banks are supplied. Full-only callers
retain the existing graph by default. Supplying fast segments without profile
banks is an error, so a missing integration cannot silently run full experts.

A new private capture constructor authenticates each completed output view
against the producer's segment plan, including its byte offset and row extent.
Slices crossing different profiles are rejected. Full slices record routes and
samples against bank zero. Fast slices retain the completed-FFN dependency and
produce the standard success status without changing any full-model journal
bytes. Backend support checks independently validate that policy against the
producer rather than trusting a claimed profile on the capture node.

The metadata test checks mixed full/Fast1/Fast2 segment endpoints, capture
bindings, cross-profile view rejection and missing-bank rejection. It and the
existing bulk layout test passed in 0.07 seconds. A new actual GPU graph runs
three six-row segments through the bulk producer and capture nodes with resident
IQ2/Q2 fallback experts. It verifies full route increments, byte-identical fast
journals and success completions, and rejects a forged capture policy. It and
the ordinary bulk numerical regression passed in 0.49 seconds. Receipts are
`state/qualification/fast-serving/packed-profile-gpu-tests.log`,
`packed-profile-build.log` and `packed-profile-gpu-build.log`.

This connects policy within the graph composer, not yet the entire production
prefill path. The production adapter still needs profile-bank snapshot retention,
profile propagation through staged scheduling, and fast-aware chunk commit
validation. Single-request verification, Fast1 demand hints and HTTP admission
also remain. Public aliases remain disabled; end-to-end quality and throughput
have not yet been established.

## Cohort prefill snapshot and commit integration

Cohort admission descriptors now carry each request's serving profile. The
coordinator propagates it through member stagers and layer boundaries to the
packed producer. If any live member is fast, it retains a profiled layer
snapshot covering active weights, hidden preferred fallback owners and ready
IQ1 storage. The production packed-graph adapter selects banked descriptors for
those segments. Full-only cohorts retain their existing snapshot and graph.
Publication remains outside the layer's execution boundary.

Fast members submit zero-observation intervals for every layer to the existing
GPU chunk validator. This accepts an honestly empty journal, rejects even one
accidental route observation, and leaves committed full-model evidence
unchanged. After validation, the registry excludes fast commits from its full
sampling counter and promotion-window progression. Failed commits advance no
counter. Non-cohort fast prefill is still explicitly unsupported at this stage;
it cannot silently execute the ordinary full-policy FFN.

Two CPU checks passed in 0.07 seconds, including valid and invalid cohort
profiles. Four GPU checks passed in 9.44 seconds: actual profile capture,
existing full-model engine cohort, prefill journal validation/merge, and compact
worker/snapshot ownership. The snapshot fixture verifies that both native and
IQ1 payloads remain resident through pressure demotion until the layer lease
is released. It also separately checks registry cadence bookkeeping for rejected
and accepted fast commits versus full commits. The journal fixture exercises
actual GPU validation and no-op merging for zero-observation chunks, including
atomic rejection of an accidental observation. Receipts are
`state/qualification/fast-serving/profile-prefill-cpu-tests.log` and
`profile-prefill-gpu-tests.log`; the server and regression targets built.

Mixed-profile coordinator execution still needs qualification and startup
workspace sizing must cover the banked operator's extra route scratch. Request
admission, single-stream prefill/verification, route demand hints and real-model
HTTP/quality/throughput qualification remain incomplete. Public fast aliases
are disabled. The live full service was restarted on its existing build.

## Single-request staged prefill

The single-request stager now accepts a serving profile, obtains the profiled
layer lease when required, and carries the policy into its layer-major band.
Its cached FFN graph distinguishes profiles and uses the existing homogeneous
banked bulk operator for fast requests. The helper reuses ordinary learned or
hash routing, image-selection bias, shared-expert projections and activation
precision. Fast capture and chunk commit keep full-model journals and sampling
cadence unchanged. Full requests retain their existing graph path. Missing
profile banks are an error rather than a silent precision-policy fallback.

The production-builder metadata checks cover full/Fast1/Fast2, six and 64 rows,
learned and hash routing, image-biased routing, actual descriptor/capture
bindings, and missing-bank rejection. The complete owner-sizing test passed in
0.89 seconds. The actual GPU stager fixture now executes full, Fast1 and Fast2
single-request prefills with identical chunk boundaries and resident IQ2/Q2
fallbacks. Both fast runs produce byte-identical KV/compressor state to that
full-policy compact reference, while preserving the full journal and sampling
counter. Existing checkpoint/resume/cancellation assertions remain in the same
fixture. It and the existing full-cohort engine regression passed in 2.82
seconds. Receipts are `state/qualification/fast-serving/single-fast-prefill-cpu-tests.log`
and `single-fast-prefill-gpu-tests.log`; the native server also built.

This is synthetic prefill qualification, not real-model quality or throughput
evidence. IQ1 numerical kernels and preparation have separate tests; the new
single-request fixture deliberately checks the resident fallback case. Startup
workspace receipts still need to cover profiled graph scratch; gathered
single-stream verification/decode, native request admission, fast route demand
hints and mixed real HTTP workloads remain incomplete. Fast aliases stay
disabled. The live full service was restarted on its existing build.

## Gathered decode and verification profiles

The gathered graph builder now receives immutable per-row profile metadata and
includes it in the cache key. Numerical FFN slices containing fast rows select
the profile banks; full-only slices retain the ordinary operator. The existing
row-identity upload still supplies the actual request identities to kernels.
Invalid profile values are rejected before starting an adaptive transaction.
Learned and hash-routed gathered branches use the same binding policy.

Paged batch commits count retained full-profile rows toward the full model's
sampling cadence. Fast-only batches leave the observation lease uncommitted,
restoring the original journal when released. Joint speculative cohorts apply
the same rule after validating and merging their independent row images. Fast
rows remain numerically evaluated and retain KV normally; only their full-model
promotion/calibration evidence is excluded. Clearing unused row identities on
admission prevents stale profiles from entering a later smaller transaction.

Four actual GPU checks passed in 4.77 seconds. The new gathered test switches
full, Fast1, Fast2, mixed and full again on the same runtime, checking graph
selection/cache reuse, compact-fallback logits, unchanged all-fast journals and
full-only cadence increments. The new cohort mode exercises mixed profiles at
eight/nine rows and all-fast profiles at twelve rows, comparing logits, argmax,
features and state with independent per-sequence execution, and validating all
cumulative journal images through the production merger. Existing full target
and full cohort regressions passed alongside them. Receipts are
`state/qualification/fast-serving/gathered-profile-gpu-tests.log` and the
`gathered-profile-*-build.log` files. The native server built; the live full
service was restarted on its existing build.

Remaining integration includes native slot admission and scheduler propagation,
startup workspace receipts for profiled graphs, compact preparation demand
hints, and real-model HTTP continuation/concurrency/quality/throughput checks.
These tests use existing resident IQ2/Q2 fallbacks; they do not establish the
quality or speed of an IQ1-dominant real model. Fast aliases remain disabled.

## Native request admission and scheduling

The native engine now overrides the explicit profile-aware admission entrypoint.
Text, prefix restoration and image admission pass the profile directly to slot
allocation; legacy entrypoints retain full policy. Invalid profiles and fast
profiles on a nonadaptive engine fail before claiming a slot. No temporary
engine-wide precision switch is used. Pending single-prefill and cohort jobs
read the admitted slot profile and pass it to their stagers.

Standalone speculative verification also passes the slot profile when creating
its verification-row identities. This was a separate path from ordinary
gathered decode and joint cohorts and previously defaulted those rows to full
policy. The change keeps expert selection and full-observation isolation
consistent when the engine switches between speculative and ordinary rounds.

Three actual engine GPU tests passed in 7.47 seconds. The new profile mode
admits three mixed or all-fast requests, with both short gathered-prefill and
257-token bulk-prefill prompts, and drives them through speculative decode
with accepted and rejected draft fixtures. It asserts the stored slot profiles,
completion, full-only sample ownership and unchanged full sampling counters for
all-fast workloads. A further Fast2 case captures a prefix checkpoint, retires
the first request and restores it into a new request before continuing decode;
full-model cadence remains unchanged. Existing full-model bulk and cohort
engine regressions passed alongside the new test. Receipts are
`state/qualification/fast-serving/profile-admission-gpu-tests.log` and
`profile-admission-*-build.log`. The native server built and the live full
service was restarted on its existing build.

Public HTTP aliases remain disabled until startup workspace sizing, background
compact-demand integration and real-model HTTP/quality/throughput qualification
are complete. Native synthetic admission tests do not establish those gates.
The profile-aware scheduler cache domains introduced earlier remain responsible
for separating full/Fast1/Fast2 prefix-cache keys, including persisted entries.

## Startup verification and single-prefill workspace union

Prepared-model verification facts now request a reservation covering both
ordinary and banked expert graphs. Verification sizing constructs each real
graph topology and takes the maximum arena, temporary, metadata and upload
requirements; kernel scratch uses the existing serialized-evaluation
accumulator. Missing bank descriptors reject the profiled sizing request. The
banked sizing topology uses full row identities because identity values do not
change this operator's allocation layout; executable graphs continue to select
policy from actual request identities. This also applies when the startup
working-set builder supplies cohort metadata.

Single-request prefill owner requests carry the same union requirement through
startup and operating-horizon sizing. Each FFN phase measures ordinary and
banked production graphs and reserves their maximum. Attention and the other
phases retain their own measurements. The two fast profiles share the banked
bulk workspace layout, including selected-route scratch; the IQ1-capable graph
is used for this bound. Full-only sizing callers retain the previous default.

Two CPU sizing checks passed in 2.35 seconds. Added checks compare ordinary,
profiled and union verification arenas at one, three and five rows, verify the
actual banked operator parameters, and reject missing descriptors. Prefill
checks confirm that the banked FFN's extra temporary bytes are included while
the attention arena stays unchanged. Existing owner-envelope checks remain in
the same test. The full bulk and mixed-profile native engine GPU regressions
passed in 5.72 seconds. Receipts are
`state/qualification/fast-serving/profile-workspace-cpu-tests.log` and
`profile-workspace-gpu-tests.log`, with the related build logs. The native
server built and the live full service was restarted on its existing build.

Packed-cohort prefill sizing still requires a profile-aware union. Background
compact-demand submission and real-model HTTP/quality/throughput qualification
also remain; these partial memory-sizing checks do not establish those gates.
Public aliases remain disabled.

## Packed-cohort startup workspace union

Packed-prefill sizing now measures ordinary and profile-banked producers for
every existing admitted row/member case. Metadata class deduplication compares
the combined pair of schemas, preserving the existing limit on model binding
classes. Each measurement contributes to the same peak reservation; it does not
sum mutually exclusive graph arenas. Banked measurements include an IQ1-capable
member, and larger cohorts include the full and IQ2 capture bindings. Profile
values change dispatch/capture behavior but not the banked scratch layout.

The cohort owner request propagates this requirement to both member sizing and
the packed producer. Startup selects it from the prepared-model facts alongside
ordinary verification and single-prefill sizing. Existing diagnostic endpoint
mode remains diagnostic; it cannot substitute for production's exhaustive
row-width family.

Two CPU checks passed in 0.93 seconds. A header-only 40-layer/384-expert model
checks the endpoint union, extra temporary bytes, unchanged metadata class count
and doubled ordinary/banked topology measurements. A separate packed graph
check verifies equal workspace bytes and graph node counts for full-only,
all-Fast1, all-Fast2 and mixed banked policies. No expert payload is allocated in
these tests. The mixed/all-fast native engine regression passed in 3.43 seconds.
Receipts are `state/qualification/fast-serving/packed-profile-workspace-cpu-tests.log`,
`packed-profile-workspace-gpu-tests.log` and `packed-profile-workspace-build.log`.
The native server built; the live full service was restarted on its existing
build.

Real prepared-model startup still needs qualification with the new receipts.
Fast1 routing must be connected to background compact demand, followed by
HTTP continuation/concurrency and real-model quality/throughput checks. Public
aliases remain disabled pending those steps.

## Fast1 route demand integration

Fast1 now submits bounded samples of actual router IDs to the background IQ1
queue. The helper copies at most 32 IDs from one routed row, ignores invalid or
duplicate expert IDs, and performs no read for full or Fast2 policy. Single and
packed prefill retain their packed ID output until the post-compute sample.
Gathered decode/verification retains the corresponding ID outputs using typed
operator metadata, samples once every eight positions, and rotates the starting
layer to avoid always favoring early layers when the bounded queue fills.
No activation, weight or full-model calibration record is copied for these
hints. Speculative Fast1 inputs may also provide hints; these are preparation
preferences, not committed full-model evidence.

The queue entrypoint uses a try-lock and never performs source I/O or waits for
preparation. The worker rejects an impossible payload cap before warming the
process-global IQ1 encoder tables, and a missing loader result now becomes a
reported optional-preparation failure rather than a null dereference. Existing
IQ2/Q2 fallback remains available throughout preparation. Sizing uses the same
builders and includes ID-output retention for the profiled topology.

Owner-published metrics now include `fast_experts`, labeled
`sampled_fast1_demand`: hints, queue/ready counts, prepared/published/cached
versions and bytes, evictions, deferrals, failures and dropped hints. These are
sampled preparation/cache counters, not an exact fraction of inference routes
that used IQ1. HTTP reads the existing owner snapshot and does not touch GPU or
registry owner state.

Four CPU checks passed in 2.37 seconds: bounded demand sampling/no-read policies,
packed policy workspace checks and both prefill/verification sizing regressions.
Three GPU checks passed in 12.97 seconds after the metrics changes: native
mixed/all-fast profile serving, full-model bulk serving and the asynchronous
worker. The native test asserts that Fast1 generates hints, Fast2 continuation
does not, and full-model sampling remains isolated. The worker test also checks
that owner metrics match the dedicated cache snapshot. Receipts are
`state/qualification/fast-serving/fast-demand-cpu-tests.log`,
`fast-demand-gpu-tests.log` and the related build logs. The native server built;
the live full service was restarted on its existing build.

The real prepared-model startup and public HTTP profiles still require
qualification, including actual IQ1 preparation/cache coverage, continuations,
concurrency, summary quality and cold/warm throughput. Public aliases remain
disabled pending this qualification; synthetic tests do not establish it.

## HTTP capability gate and real-model qualification in progress

The DeepSeek backend now advertises fast profiles only after a complete derived
startup workspace plan and initialized profile tables. Ordinary full serving
remains available independently. Both standard and Codex-style model discovery
list supported aliases. Multi-model routing preserves a supported fast alias
when handing the request to the same backend/capacity entry, rather than
rewriting it to full policy.

The HTTP lifecycle test passed in 6.05 seconds, including supported-alias
discovery in both schemas and existing rejection of unavailable/unknown aliases.
The native engine capability/admission regression passed in 3.42 seconds; it
checks that the admission flag gates advertisement and invalid profiles remain
unsupported. The native server built. Receipts are
`state/qualification/fast-serving/profile-http-cpu-tests.log`,
`profile-http-gpu-tests.log` and `profile-http-build.log`.

A real-model qualification process is now running on localhost port 8143 using
`build/fast-server/ds41-server`. The normal user service is deliberately stopped
while this process owns the GPU lock. Its prepared weights passed the updated
memory admission; after loading weights/MTP it is computing operating workspace
bounds. A debugger inspection confirmed metadata sizing activity, not an expert
I/O wait. Readiness and inference have not yet been established.

`tools/qualify_fast_profiles.py` is the real HTTP check driver. It records model
discovery, five factual summary checks, per-profile continuations, three
concurrent continuations, request timings and initial/final metrics. A waiting
qualification job will invoke it when the endpoint becomes available. Runtime
and client receipts are under `state/qualification/fast-serving/`: `runtime.log`,
`runtime.pid`, `runtime-build.json`, `http-qualification.log` and, when requests
begin, `http-qualification.json`. The build manifest records the running binary
hash. No real-model quality, throughput, public deployment or goal-completion
claim is made yet. No completion notification has been sent.

### IQ1 bootstrap capacity correction (2026-11-13)

The first real HTTP qualification completed all three aliases, continuations,
and concurrent requests, with five summary facts correct for each alias.
However, Fast1 published zero IQ1 experts: optional native overlays left less
room than the source/output/scratch preparation peak. These results therefore
measure IQ2 fallback, not successful IQ1 serving, and are preserved separately
in `state/qualification/fast-serving/http-qualification-fallback-only.json`.

IQ1 preparation now requests reclamation even before its first cached version.
The owner retires a cold optional native overlay, retaining resident IQ2, and
waits for physical retirement credit before considering another victim. Native
promotion scheduling reserves one preparation peak while fast work is pending.
No fast routing evidence enters full-model promotion or calibration statistics.

The GPU worker regression passes with an initially native-filled budget, and
checks IQ1 publication, resident fallback availability, and unchanged full
load/publication counters. Existing exact codec bytes, cancellation and leased
retirement checks also pass. Real-model verification remains outstanding.
