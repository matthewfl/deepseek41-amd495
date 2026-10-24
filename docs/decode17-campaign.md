# 64K decode 17 TPS campaign

## Current decision (2026-10-24)

**The clarified fixed-suite performance gates passed.** The preselected four
independent 64K contexts each completed 256 outputs: pooled sustained decode
**17.024515302 TPS** (1020/59.9136 seconds), pooled prefill **506.338307016 TPS**,
minimum individual prefill **503.014896413 TPS**. Functionality, strict target
settings, normal expert publication, zero process swap, matching payload hashes
and clean GDB0 passed. See [independent audit](performance/blockwalk-diverse64k-qualified-evidence.md).

This is a modest 0.1442% decode margin on one fixed diverse suite, not a universal
prompt/concurrency guarantee. Individual decode rates are 16.678767/19.174807/
16.101331/16.463509 TPS; the user-approved gate is pooled throughput, not every
individual decode exceeding 17. The additional cached follow-up is excluded.
Source weights and power policy remain unchanged. The audited B2 manual preset
is now enabled for strict MTP with two configured slots. All 92 policy settings
match the qualified environment; 24 configuration tests and the schema-only
`scripts/serve.sh --check` pass. Other serving modes retain their policy and
explicit qualifier overrides still apply. Launch manually with `scripts/serve.sh`;
no service or autostart was installed. Unmeasured HC/MTP replay prototypes remain
isolated and are not part of this delivered profile.

### Previous fixed-suite attempts

The decisions below are historical snapshots superseded by the qualified result
above; their former unmet/no-promotion statements describe those trials only.

The user clarified acceptance: pooled sustained decode across four distinct
preselected 64K sequences must reach 17 TPS, with every full 64K prefill at least
500 TPS. The fixed suite uses 256 outputs per sequence, excludes the first
prefill-supplied output and pools 1020 outputs divided by summed decode seconds.
The extra KV-reusing follow-up is excluded; arithmetic mean is reported separately.

The first fixed-suite run completed all four cases with **16.839519 TPS pooled
decode**, **506.069693 TPS pooled prefill** and **502.080767 TPS minimum prefill**.
The clarified goal remains unmet by 0.953% decode throughput. Individual decode
rates were 16.821690/18.596985/16.143736/16.032392 TPS. Functionality, strict target
verification, zero swap, unchanged policy and GDB0 passed. No default is promoted
and no completion notification has been sent. See [suite evidence](performance/diverse64k-normal-evidence.md).
The subsequent native B3/paired qcap4 fixed-suite trial completed with
**16.698645 TPS pooled decode**, **506.490922 TPS pooled prefill**, minimum
**502.607136 TPS**. It is not a win over B2; the original B2 suite remains best
at 16.839519. Strict checks, zero swap, normal publication and GDB0 passed.
See [B3 suite evidence](performance/b3-diverse64k-normal-evidence.md).
Further work requires a measured mechanism, not unchanged-run selection.

### Previous two-case decision (superseded acceptance scope)

The latest normal native B2/paired qcap3 profile with exact static norm mirrors
and buffered replay signatures measured **517.262 prefill, 16.850 cold decode
and 20.956 continued decode TPS**. It is the best observed joint candidate so
far, but cold remains 0.89% short of 17. Strict target checks, zero swap, normal
publication and GDB0 passed. No profile is promoted and no completion
notification has been sent. See [the audit](performance/norm-signature-normal-evidence.md).
Source weights are unchanged; actual 169 mirrors exclude four matrix-shaped
Engram norms. Full results cannot be combined with other profiles.

### Previous fixed B3 qualification

The latest fixed native B3/qcap4 six-slot qualification measured **511.106 TPS
prefill, 14.535 TPS cold decode and 16.698 TPS continued decode**. The joint goal
remains unmet; see [the fixed-profile audit](performance/fixed-b3-qcap4-normal-evidence.md).
Actual wide forwards, strict target verification, normal publication, zero swap
and clean GDB shutdown passed. Cold used 53 rounds and continuation 23. The
conditional offline yield estimate did not forecast the serving result. No
profile is promoted; source weights remain unchanged and no completion
notification has been sent.

Before the latest norm/signature run, the older paired B2/four-entry profile was the best observed joint
candidate at 16.755/17.944 TPS, and still fails cold. Individual passing cold
and continuation rates from different profiles cannot be combined. Further
full-model trials are on hold pending bounded source/component investigation.

### Previous paired B3 / six-entry qualification

The six-slot replay qualification measured **514.010 TPS prefill, 16.182 TPS
cold decode and 16.451 TPS continued decode**. The joint goal remains unmet;
see [the audit](performance/replay6-normal-evidence.md). Six live executables
and 29,121 accepted HIP nodes were observed within unchanged limits. The cold
snapshot had zero executable LRU evictions versus three in the four-slot B3 run,
but yields and width choices changed; this does not establish an isolated TPS
benefit. Cold used 60 rounds and continuation 26. No default is promoted and no
completion notification has been sent.

### Previous paired B3 / four-entry qualification

The preceding native B3 / paired qcap4 qualification at clean `c170232`
measured **515.260 TPS cold prefill, 16.612 TPS cold decode and 21.638 TPS
continued decode**. The joint goal remains unmet: cold needs 2.34% more
throughput, equivalent to about 3.24 ms per observed round. Prefill and
continuation pass in this same profile. See [the audited evidence](performance/b3-qcap4-normal-evidence.md).
Strict verification, unchanged target precision, normal publication, zero swap,
unchanged power policy and clean GDB shutdown passed. No default is promoted
and no completion notification has been sent.

Cold used 54 rounds (26 q2, five q3, 23 q4); continued used 19. The cold request
snapshot adds seven captures, 35 replays, 13 warmups and three executable LRU
evictions; these snapshots include intervening work and are not a per-kernel
decode trace. Three widths can require six steady variants, while the current
cache has four slots. A bounded six-slot experiment will retain the existing
32,768 aggregate HIP-node, 8 MiB signature and dedicated opaque limits rather
than assume unbounded cache growth. The sparse q3 cost estimate alone does not
prove churn caused the cold gap. A small residency/invalidation test precedes
any further full-model qualification.

### Previous B2 prefix-overlap qualification

The integrated prefix-overlap and F16-mask normal qualification at clean
`1cc09fe` completed: **510.603 TPS full cold prefill, 17.075 TPS cold decode,
and 16.093 TPS continued decode**. The joint goal remains unmet. The continued
case needs 5.64% more throughput; cold and prefill pass in this same configuration.
Raw evidence: `~/.cache/ds41-runs/decode17-b2-cache4-prefix-f16mask-normal-v1/`.
GDB exited 0, swap stayed zero, the continuation retained 65,663 KV tokens,
strict verification and normal expert publication remained enabled. A timed
q2 log proves actual prefix execution (109 prefix / 5,253 suffix nodes), not
that every eligible round took the split path. No default is promoted and no
completion notification has been sent.

Cold produced 127 post-prefill outputs in 56 rounds; continued produced 63 in
29. Accepted proposals were 71/99 and 34/53. Measured q3 costs were
134.742/135.251 ms, while exposed Engram wait was 1.726/0.393 ms per round.
The continued deficit is therefore not explained by a large remaining exposed
Engram wait. Different trajectories and adaptive rosters still prevent isolated
causal comparison with earlier runs. The next bounded investigation evaluates
whether a third proposal under the existing confidence controller can improve
yield enough to pay for a wider verification batch; it is not an assumed gain.

### Previous early-cohort qualification

The preceding native qualification, [early-cohort prefetch](performance/engram-early-normal-evidence.md),
finished cleanly with **515.093 TPS prefill, 16.209 TPS cold decode and 14.350
TPS continued decode**. It does not meet the joint goal. Cold used 59 rounds,
continuation 33; the prior four-entry profile used 56 and 25. Observed cold round
wall time fell from about 135.4 to 132.9 ms and exposed wait from 2.503 to 1.599
ms, but lower accepted-token yield outweighed that saving. Expert rosters and
output trajectories differ, so this is not isolated causal timing evidence.
Actual early cohorts were reused 92/92 with no mismatch, read failure or cancel;
strict target settings, zero swap, normal publication and GDB exit 0 passed.
No default was promoted or completion notification sent.

The next bounded experiment checks whether the key-independent GPU prefix can
overlap the remaining read wait; see [the allocation and rollback plan](engram-prefix-split-feasibility.md).
The confidence-width accounting audit did not establish a policy bug. The
corrected chronological MTP replay reproduced all 78 native hidden/confidence
states byte-for-byte; marked Q8 dense draft weights were slower and did not
improve cold accepted-prefix yield. That branch is closed rather than another
full-model trial; see [the replay evidence](measurements/chronological-draft-replay-2026-10-24/results/README.md).

The [fresh decode-only profile](measurements/decode-only-profile-2026-10-24/actual64k/README.md)
now covers all 83 timed rounds, with no warmup/prefill kernels. Dense MXFP8
kernels consume about 39–41 ms per round and expert FFN about 36–41 ms under
instrumentation. These are diagnostic costs, not normal-serving rates. Current
parallel work validates the production Engram split with an actual transaction
rollback/replay oracle. The [persistent BF16/F32 vector screen](measurements/dense-static-shadow-2026-10-24/README.md)
passed its numerical checks but regressed every one of 40 paired conditions;
that alternative is rejected. The [corrected marked Q4_K draft-only screen](measurements/chronological-draft-replay-2026-10-24/q4-marked/README.md)
also failed: incremental core latency increased by about 0.17 ms and cold
accepted proposals fell from 75 to 70 on the known conditional branches. No
full-model trial is justified for either dense proposer conversion. The first
split runtime test correctly failed
because its expected prefix path did not execute; it remains isolated pending
an explanation and successful execution proof. Neither experiment is promoted
or credited with an unmeasured gain.

### Previous four-entry qualification

The four-entry replay qualification at clean `5dfcf04` has now completed:
**518.980 TPS cold prefill, 16.755 TPS cold decode and 17.944 TPS continued
decode**. The joint goal remains unmet: cold needs another 1.46% throughput.
Raw evidence is in
`~/.cache/ds41-runs/decode17-q3-seed-block2-confidence-replay4-normal-v1/`.
It used the paired B2 configuration below, with unchanged target arithmetic,
expert codecs and power settings. GDB exited 0; readiness and final swap were 0.

Request snapshots establish four captures, 47 replays and six warmups between
warmup retirement and cold retirement, with zero executable evictions. That
interval includes prefill, so these are not decode-only counters. Cold used
18 q2 and 38 q3 rounds, producing 127 outputs in 56 rounds. Measured width
costs were 119.422 and 139.921 ms. Continued used 25 rounds and passed despite
six executable LRU evictions in its interval. The model reached four live
executables and 18,281 HIP nodes, below the admitted four-entry bounds.
All 15 missing-resident-lease fallbacks were already present after warmup;
neither timed request increased that counter.

Further cache growth does not address the observed cold bottleneck. Exposed
cold Engram wait was 2.503 ms per round, versus 0.211 ms in the previous paired
run. About 2 ms per round would close the current gap, but the variation is
not proof of removable cost. The next investigation checks exact read overlap
and IO behavior before another full-model qualification. No completion
notification has been sent and no serving defaults have been promoted.

### Earlier two-entry results

The goal is **not met**. The latest completed normal qualification,
[block-2 evidence](performance/draft-block2-normal-evidence.md), measured
**518.618 TPS cold prefill, 15.825 TPS cold decode and 19.012 TPS continued decode**.
Prefill and continuation pass; cold needs 7.42% more throughput. Both decode
cases must pass 17 TPS in the same configuration. No completion notification
has been sent and no serving defaults have been promoted.

Actual checkpoint geometry remains five. Three request summaries prove effective
block two and qcap three with completed forwards. Strict target verification,
actual replay, retained KV, zero swap, normal expert publication and clean shutdown
passed independent audit. Native replacement and normalized ranking were off.
The run used the unchanged balanced OS profile and unknown chassis setting.

Cold yielded 127 outputs in 56 rounds (71 accepted proposals), whereas continued
yielded 63 in 23 rounds (40 accepted proposals). The earlier block-3 normal run
measured 524.342 prefill / 17.054 cold / 15.070 continued TPS. Round time changed
little; acceptance trajectories and expert rosters differ, so individual best
cases cannot be combined into a qualification.

The actual cold/continued capture run is [diagnostic only](performance/draft-block2-diagnostic-evidence.md).
All 78 captured rounds passed identity/shape checks. Head-only replay recovered
proposals and scalar confidence without loading the target; independent CPU and
production confidence differed by less than 1e-7. The [causal controller analysis](measurements/confidence-controller-captured-2026-10-24/README.md)
suggests about 3% conditional continued gain but cost-sensitive cold behavior.
These fixed-state scenarios are not trajectory TPS. The subsequent bounded block-size check favored block two for cold decode;
see the [same-state comparison](mtp-current-phase-block-screen.md).
The existing paired confidence controller has since completed normal
qualification: **516.448 prefill / 15.805 cold / 18.579 continued TPS**.
It did not improve the joint result. Cold rounds were about 5% faster but
accepted-token yield fell by about 5%, cancelling the benefit. No default was
promoted; see the [paired-run audit](performance/draft-block2-paired-confidence-evidence.md).

The [hard-cohort head comparison](measurements/draft-head-hard-cohort-2026-10-24/README.md)
also rules out increasing draft shortlist size here: full BF16, 1K and 4K
produced identical two-proposal chains on all 78 captured states. Larger heads
add cost without recovering these rejected proposals.

The next investigation measures replay reuse. Paired widths recorded 18
captures / 38 replays / 52 eager warmups, versus fixed widths' 6 / 73 / 25.
These whole-run counters are not a cold-only cost estimate. A bounded synthetic
screen confirms capture cost can be material; memory pricing, actual variants
and invalidation causes must be established before enlarging the cache.
No new width controller or reduced target precision has been deployed.
The detailed blocking-only baseline paragraph below is historical evidence.

Both timed cases had no SDK or perf attached. Perf sampled only the subsequent
cached diagnostic; independent clock analysis found zero timed-case samples.
GDB exited0, process swap stayed0, actual HIP wait flags4 were verified before
serving, and strict acceptance/indexer/weights remained unchanged. The timed
owner published56versions/49hot versions with0load failures. Terminal replay
counts include the post-timing diagnostic and are not timed-only counters.
Different rosters and proposal acceptance prevent attributing the entire
throughput difference to wait policy.

The user explicitly requires the **current chassis power mode and Linux CPU
policy to remain fixed**. No BIOS, P-MODE, CPU governor, EPP or clock changes
will be used to meet the goal. On2026-10-24 `powerprofilesctl` reports balanced,
CpuDriver=amd_pstate, PlatformDriver=placeholder and CPU EPP=balance_performance.
This does not identify the separate chassis-button mode; the user believes it
is Silent. Software work must meet the original throughput targets under the
unchanged settings. No hardware-mode change is pending.

Prior pinned normal q3 measured506.261prefill/13.483cold/17.182continuedTPS.
The blocking run reduced sampled application CPU from~.924 to~.165core, while
background HSA use stayed~.20core. That is real software wait behavior evidence,
not a claim that waiting CPU time equals removable GPU execution. Full-model
Engram telemetry now distinguishes cold workerREAD9.424ms/round from exposed
WAIT6.033ms; full-set excluding wait is4.816ms and includes uploads/bookkeeping.
READ overlaps preparation and must not be added to WAIT.

The earlier normal q3-v2 result remains recorded as512.739 prefill,13.917 cold
decode and12.482 continued decode. Later component tests and instrumented rates
are not replacement end-to-end performance figures.

The follow-up model-free screens found no substantial replacement kernel:

- [Native-row BF16 WMMA](measurements/mxfp8-bf16-wmma-2026-10-23/README.md)
  passed its numerical screen but was much slower than native MXFP8.
- [Integer IQ2 WMMA and allocation origin](iq2-wmma-and-allocation-origin-screen.md)
  rejected the WMMA prototype and found no large NonCoherent-memory penalty.
- [Native route grid caps](native-empty-route-grid-screen.md) preserved outputs
  but regressed active routes; the entire empty-route stage is only a few ms.
- [Gufo IQ2 row-group reuse](gufo-iq2-rowgroup-reuse-screen.md) retained this
  engine's per32 Q8_1 activation precision and passed the numerical screen,
  but regressed compact/mixed full pipelines. These prototypes are diagnostic
  sources only; they are not production dispatches.

The [existing fused router](router-fusion-screen.md) is a proven bitexact
component improvement of roughly 0.7–1.2 ms per forty-layer round. The qualifier
now exposes `--fused-router 1`, default off. Its combined normal-serving impact
has not yet been measured. It cannot close the gap by itself.

The [dense-Q4_K proposer experiment](measurements/mtp-dense-q4k-2026-10-23/README.md)
completed offline on 32 captured states. Warm forward median improved from
14.60 to 11.01 ms, but proposals matching the observed native proposals fell
from 64/64 to 62/64 and accepted-prefix sum fell from 60 to 58. All 54 untouched
tensors were byte-identical. This is not a demonstrated full-serving gain;
the variant has not been promoted. The target checkpoint and strict target
verification remain unchanged.

The corrected exact-indexer profile has now completed at
`~/.cache/ds41-runs/decode17-q3-exact-replay-router-pinned-profile-v1/`.
It used on-fault process pinning, the fused router and kernel-only SDK tracing
plus CPU sampling. GDB exited0, process swap was0 at readiness/timed/completion,
and normal adaptive operation published76 versions by the timed snapshot.
Actual HIP replay executed:6 captures,85 replays and0 fallbacks. This validates
the pinning/replay combination, not throughput attainment: all instrumented
rates remain diagnostic. The earlier binary-indexer/swap-affected profile remains
excluded; its `baseline-exclusion.json` is retained.

In the corrected profile, cold native decode used62 rounds averaging182.92ms
wall and138.31ms kernel union. Named expert FFN kernels used47.09ms/round,
including21.60ms compact gate/up and18.39ms compact down. Continued decode had
a similar46.91ms named FFN budget. Native expert projections were only about
3.3% of total GPU kernel time, so optimizing their empty-route overhead cannot
close the remaining gap. These source-name sums do not establish critical path
or separate target and draft ownership.

The SDK/CPU profile also increases package CPU power: cold decode median CPU
core power14.34W versus7.08W in the earlier normal q3 run; GPU clocks were1483
versus1707MHz. Different output/roster trajectories prevent isolated causal TPS
claims, but SDK HSA polling is a clear instrumentation caveat. A subsequent
normal qualification will collect CPU-only samples **after** its timed requests,
using the same loaded server, to distinguish application work from SDK overhead.
[Replay-retirement audit](replay-retirement-q3-v2-audit.md) also corrects the
interpretation of23 prior evictions: they count occupied signatures, including
uncaptured warmups, rather than23 destroyed HIP executions.
The completion notification remains withheld until both throughput targets
and the qualification requirements below actually pass.

## Goal and acceptance

Reach at least **17 sustained decode tokens/s at 64K context**, while a complete
uncached 65,536-token prefill remains at least **500 tokens/s**. Qualification
must cover both the 128-output cold request and 64-output cached continuation
using the same serving configuration. Exclude the first prefill-produced output
from decode TPS. Normal adaptive expert residency, continued KV reuse and HTTP
serving remain part of final qualification. Instrumented traces are diagnostics,
not headline timings. Each timed request has a ten-minute limit.

Quality must not be traded away to meet the rate. Near-tie acceptance remains
`1.0` (exact matching); the approximate indexer remains disabled. Existing model
weights/codecs and official-reference drafter arithmetic are the baseline.
Arithmetic/kernel changes need independent numerical checks and appropriate
real-input quality evidence; bitwise output identity is sufficient but is not
itself the only possible evidence of unchanged quality. New lower precision or
approximate pruning cannot be silently substituted for this baseline.

The prior untraced reference-MTP fixed-q3 result was 511.49 prefill TPS,
10.96 sustained cold decode TPS and 14.76 continued TPS. Its full prefill has
only about 2.95 seconds of margin to the 131.072-second prefill limit. The new
17 TPS budgets are 7.4706 seconds for 127 subsequent cold outputs and 3.7059
seconds for 63 continuation outputs. Those historical rates are context, not a
fresh qualification of this campaign.

## Parallel work

The root agent owns integration, fresh full-model profiles, quality/performance
qualification and the completion notification. Isolated worktrees contain three
parallel investigations:

- `perf/ffn17`: routed expert kernels, unchanged compact/native encodings and
  activation semantics, checked with shape-matched synthetic GGML pipelines.
- `perf/verify17`: exact history mapping, verification topology reuse, attention,
  indexer and scheduling. Causal row identity and all speculative rollback,
  observation-journal and expert-lifetime rules must remain correct.
- `perf/linear17`: large projections/heads and efficient existing speculation
  settings. Avoid redoing bandwidth-limited launch sweeps without a new reason.

All GPU execution and substantial builds share
`~/.cache/ds41-gpu.lock`; compilation and GPU benchmarks must not overlap on
this package. Small CPU tests and source work can proceed concurrently. Use up
to 32 build threads and bounded random-data tests before full model runs.

## Findings so far

Large two/three-column MXFP8 projections already reuse their weight reads and
approach measured memory bandwidth. A direct-F32 weight decode screen regressed
dominant shapes and was rejected. Native FFN scalar decode representation has
promising bit-identical component savings, pending whole-pipeline qualification.

Exact compressed-history lengths currently change the verifier topology key
nearly every round. Padded physical maps may amortize graph construction if
newly emitted compressed rows retain their true logical index before padding;
merely appending after padded history is incorrect. HIP graph replay has separate
compile-time and expert-demand lifetime gates, so CPU topology reuse alone must
not be described as HIP replay. This work is under investigation, not a proven
speedup.

The fresh baseline trace uses the current native binary with reference MTP q3,
exact indexer, binary vocabulary and normal adaptive residency. It completed all three HTTP requests
under GDB/rocprof with GPU, API and ROCTX tracing. The profiler wrapper chained
SIGTERM after flushing, giving GDB exit255 rather than clean server shutdown;
this is diagnostic evidence only, not a passing qualification. Process swap was
zero. Raw evidence is under `~/.cache/ds41-runs/decode17-baseline-profile/`. The headline threshold gate
explicitly rejects instrumented runs as proof of goal achievement.

SDK timestamp bracketing independently verified `CLOCK_MONOTONIC`, not the
also-recorded raw clock. The joined analysis uses that verified domain. Across
60 cold speculative rounds the mean wall cost is233.3ms and GPU kernel union
177.0ms; 31 continued rounds average227.6ms wall and174.8ms GPU. These instrumented
figures include tracing overhead and cannot be converted into headline TPS with
a uniform correction. Dominant cold GPU dispatch costs per round are53.5ms
linear,52.6ms routed FFN,29.7ms attention and14.6ms indexer. CPU graph reuse and
compact FFN are therefore primary integration candidates; WMMA attention is
already active. The full joined JSON is
`~/.cache/ds41-runs/decode17-baseline-profile/analysis.json`.

The graph map bucket candidate passes143 bit-identical output comparisons,
long64K q1..5 rollback/continuation and metadata topology/allocation checks. It
remains opt-in until integrated performance/quality qualification. An exact
nativeFP4 U32 extraction improvement is integrated; its measured native pipeline
saving is only4–8%, and native work is a small share of this trace. Compact FFN
down-projection is the more important ongoing kernel experiment.

The goal remains active until both rates and quality/function requirements are
verified. Send `~/notify-matthew.sh` only after completion; no automatic launch
service is installed.

## Integrated comparison in progress

The one-load settings grid restores the same real 65,536-token checkpoint for
each case, with strict greedy acceptance and expert publications frozen solely
to isolate the comparison. Its first exact-map q3 case measured 10.376 TPS;
bucketed q3 measured 11.213 TPS (+8.1%), with all 128 generated token IDs and
acceptance counts identical (61 accepted of 130 proposed). This is a diagnostic
comparison, not normal-adaptive HTTP qualification or proof of the goal.
Evidence: `~/.cache/ds41-runs/decode17-settings-grid/results.json`.

The ten-minute process deadline stopped this grid after six cases; shutdown was
therefore not clean and the complete repeated grid is not qualified. Completed
fixed-q4 and fixed-q5 cases were slower (8.473 and 6.844 TPS); adaptive-no-confidence
was 10.078 TPS initially and 11.493 on its repeat. All completed cases returned
the same tokens. Their repeated 136-token suffix prefill is intentionally
tokenwise in the serving engine, costing about 13.5 seconds per case. A future
comparison can capture at prompt length minus one instead, preserving the same
measured decode context while leaving only one suffix token to prefill.

The integrated compact down-projection candidate reuses activation sums across
four output rows and passes the agent's bit-exact component checks. The explicit
union of exact/bucketed metadata envelopes is now built; both CPU map/mask
fixtures pass (0.14 seconds total). Existing cached journal backing ownership
was audited across request retirement and is retained by the graph cache.

The synchronization audit found that most long HIP synchronization calls wait
for actual GPU work. Short calls total only about 2–3 ms per speculative round;
batching them alone cannot explain or close the remaining throughput gap. See
[the copy/synchronization audit](gathered-copy-sync-audit.md). A separate expert
prototype will test sharing IQ2 weight decoding between tokens routed to the
same expert, keeping independent accumulation and the existing unpaired path.

## Follow-up screens and current integration issue

The expert-pairing prototype was rejected: even bit-identical whole-pipeline
comparisons regressed when routes did not overlap, and favorable q3 overlap
gave only 1.5%. See the retained expert evidence. Capturing only FFN kernel
launches is also a weak lever: the verified trace contains about 1.37 ms of
internal FFN GPU gaps per round, not tens of milliseconds of removable work.

The attention scheduling fixture found a better exact configuration: one head
group at 16 waves is 1.182–1.236x faster than two groups across the tested q2/q3
geometries, with bit-identical results and future-row isolation. Eight waves
was slower and was rejected. See [the attention screen](paged-attention-scheduling.md).

The first follow-up full-model launch stopped before weight loading: the new
union sizing producer exposed non-monotonic padded map lengths in the combined
attention graph's admission assumption (`present <= compressed_rows`). CPU
map/mask tests had not exercised that complete metadata graph. This is an
integration failure, not a measured throughput result; add the actual metadata
regression case and correct eligibility before retrying. Failed run evidence:
`~/.cache/ds41-runs/decode17-attention-width-grid/`.

A separate wider-verification investigation found two concrete restrictions:
native MXFP8 q5 projections split into 4+1 columns, and combined paged attention
and its backend eligibility are limited to q2/q3. The former has bit-exact
component evidence for retaining native batches through eight columns; the
latter requires causal/rollback/quality qualification before extending to q4/q5.
Neither is yet a passing full-model performance result or a promoted default.

## Wider-path integration qualification

The map-compatibility fix and q4/q5 attention eligibility are now integrated,
along with the native MXFP8 projection batching change. The following tests pass
against the integrated native backend:

- `ds41-gpu-paged-attention-batch`: 144 q2–q5 numerical/future-isolation cases,
  including ratio4 and two compressed emissions within q5 (11.08 seconds).
- `ds41-gpu-paged-mtp-engine-wide`: explicitly enabled WMMA, full acceptance and
  full rejection compared with q1 tokens, KV, features and journals (2.07 seconds).
- `ds41-gpu-paged-mtp-target-64k`: 64K target/state fixture (1.15 seconds).
- `ds41-verification-metadata-sizing`: corrected q<=5 expectations, ratio4 CSA
  geometry, 330 padded graph families, 660 policy cases and 40 CPU allocation
  oracles (1.65 seconds). The initial stale q<=3 assertion was updated; its
  subsequent passing run is the relevant metadata result.

The next diagnostic grid is running under GDB and the shared GPU lock at
`~/.cache/ds41-runs/decode17-wide-attention-grid/`. It captures at token 65,671
of the same 65,672-token prompt, restores one remaining suffix token per case,
and compares seven settings twice with 64 outputs each. It includes exact-map
q3, bucketed q3 at two/one head groups, and one-head q2/q4/q5/adaptive5. This is
still a frozen-publication comparison, not normal HTTP qualification. The
manifest records the native executable and shared-library hashes. Final
qualification still requires both sustained decode targets and complete cold
prefill under the same normal-adaptive serving configuration.

## Completed wider comparison: target still unmet

All 14 timed cases completed, each returning the same 64 token IDs (no EOS).
The process then exited1 during report finalization because optional cached
owner telemetry was absent. The original evidence therefore does **not** prove
zero publication counters or a clean qualified run. The reporting fix now saves
raw final metrics first and explicitly distinguishes unknown counters from zero;
it does not invent a snapshot or run extra idle work to manufacture one.

| Setting | Median decode TPS, two samples | Speedup still needed for 17 TPS |
| --- | ---: | ---: |
| q3, exact maps, two head groups | 11.463 | 1.483x |
| q3, buckets, two head groups | 11.790 | 1.442x |
| q3, buckets, one head group | 12.125 | 1.402x |
| q2, buckets, one head group | 12.356 | 1.376x |
| q4, buckets, one head group | 11.830 | 1.437x |
| q5, buckets, one head group | 10.062 | 1.689x |
| adaptive q2–q5, buckets, one head group | 11.502 | 1.478x |

The q2 case averages 1.703 committed outputs per round and 137.80 ms/round;
the same yield requires about 100.16 ms/round for17TPS. Q3 needs119.54ms rather
than167.61ms. The prefill capture processed65,672tokens at510.18TPS with global
two-head attention. One-head settings changed only afterward; that prefill is
not proof of full-prefill performance under a global one-head configuration.
A scoped paged-only override can preserve contiguous-prefill scheduling, but
still needs integrated qualification. Raw and derived evidence lives in the
grid directory's `results.json` and `analysis.json`.

The dense payload audit finds roughly9.62GB of logical weight traffic perq3
round, including draft/head work: about42.6ms service at226GB/s before activation
traffic, compared with the traced53.5ms linear category. It does not support
another20ms dense-only gain. See [the calculation](measurements/dense-payload-2026-10-23/README.md).
The1GiB expert allowance is a growth runway, not a fixed cache cap; raising it
is not a demonstrated speed fix, and native FP4 was slower than compact in the
existing pipeline screen. Current larger candidate work targets exact indexer
LDS occupancy. An independent audit is evaluating prompt-lookup speculation
with unchanged exact target verification.

## Normal HTTP qualification with direct paged scoring

The normal adaptive q2 run completed under GDB with a clean exit and retained
prefix continuation. It is eligible performance evidence, but **does not meet
our targets**. Its exact settings use map buckets, direct paged indexer loads,
scoped one-head paged attention, global two-head contiguous attention and strict
greedy speculation. Expert promotion remains enabled.

| Request | Cold prefill TPS | Sustained decode TPS | Decode speedup needed for 17 TPS |
| --- | ---: | ---: | ---: |
| Cold 65,536-token prompt, 128 outputs | 496.895 | 12.608 | 1.348x |
| Cached continuation, 64 outputs | — | 11.290 | 1.506x |

Sustained decode excludes the first output supplied by prefill. The cold prefill
needs 1.0063x to reach 500 TPS. Acceptance was 76.39% and 63.16%, respectively.
Normal adaptive ownership published 105 native expert versions, with no load
failures and no process swap. This is a different configuration and stream from
the frozen diagnostic grid; their differences cannot be attributed to a single
kernel change. Evidence: `~/.cache/ds41-runs/decode17-normal-direct-q2/results.json`.

The direct scorer separately passes 30 actual-GPU geometries (q1–q5,
compression ratios 1/2/4, aligned and partial tails): score bits and top-512
selection match the staging reference, with poisoned future-row isolation.
Component speedups are roughly 5.85–7.73x; this is not a whole-engine speedup.
The scoped one-head attention override also passes the 144-case numerical and
causal-isolation fixture. Neither result establishes the requested throughput.

A q3 normal HTTP run is collecting process-visible direct-scoring launch counts
and eight explicit post-timing FFN routing windows. The timed requests precede
all route readbacks. Routing evidence will determine whether conditional block
scheduling can exploit cross-token expert reuse without slowing disjoint routes;
unconditional scheduling was rejected by the existing microbenchmark screen.

## Normal q3 qualification and real-route rejection

The q3 normal run also completed cleanly, with all eight post-timing captures:
`~/.cache/ds41-runs/decode17-normal-direct-q3-routes/`. Cold prefill was
494.531 TPS (132.5225 seconds); sustained cold/continued decode was
12.190/11.768 TPS. Required decode gains remain 1.395x/1.445x. Strict acceptance
was 56.30%/51.61%. These measurements do not meet either throughput gate.
The process-wide direct-indexer counter rose from zero to 2,256 by the end of
timed requests, proving that the new path executes in actual serving. At that
point 92 native versions had been published; idle evaluation remained zero and
process swap was zero. Diagnostic requests ran afterward and are excluded.

The 320 captured layer-windows show only 14.99% redundant compact-expert route
reads, far short of the reuse needed for a large FFN gain. A controlled
single-executable test of all 320 actual geometries plus 36 synthetic cases
compared baseline, unconditional block swizzle and GPU-conditional swizzle.
Every output was bit-identical. Actual aggregate pipeline time regressed 6.84%
for unconditional scheduling; the conditional probe improved only 0.32%, which
is too small to pursue. Both production changes are rejected. See
[route reuse bounds](ffn-route-reuse-64k.md) and
[the controlled screen](ffn-adaptive-blockswizzle-plan.md).

A fresh diagnostic profile of the same normal q3 configuration is now collecting
current component costs. It must not replace the untraced qualification above.
Dense q3 kernels already load and decode weights once for all query columns;
there is no remaining simple three-query dense batching omission.

The next larger candidate is split-KV attention. Source inspection found only
12 workgroups for q3 with the scoped one-head configuration: three query tokens
and four head tiles, each walking the full selected-key sequence. Splitting that
sequence into four or five partitions offers 48–60 workgroups and a stable FP32
softmax merge. The prototype preserves masks, the sink contribution and inverse
RoPE, but partition-local maxima can change FP16 probability rounding. It stays
off by default pending comparison with both unsplit WMMA and an independent
higher-precision oracle, followed by state/quality and normal-serving checks.
This is an occupancy hypothesis, not an established speedup.

## Integrated split-KV and Engram validation

The split-KV model-free screen passed 64 full geometries and 30 tiny/empty/sink
cases, including future-NaN isolation and comparison with an independent
higher-precision oracle. Complete-graph speedups (merge included) averaged
2.44x for q1, 2.08x for q2 and 1.92x for q3 with five partitions. Error remained
comparable to the existing unsplit algorithm. These are attention-component
measurements, not engine TPS.

The rebuilt native runtime also passed the maintained 144-case attention
fixture with split5 selected for both serial and batched paths, plus the WMMA
speculative-state fixture. CPU source audits independently confirmed the
candidate was selected rather than silently bypassed by HEAD2 overrides.
The maintained source-hash and metadata-admission tests pass.

Engram I/O now batches consecutive tokens from one sequence per table, reducing
q3 from six serial batches to two. Heterogeneous sequences retain the original
path. The actual-runtime CPU fixture compares keys and history byte-for-byte
with serial preparation for q1/q2/q3/q5, tests cancellation/read failure, and
passes together with the updated mandatory-admission geometry. No separate
Engram wall-time improvement is established yet. See
[its validation](measurements/direct-indexer-profile-2026-10-23/engram-batch-validation.md).

The normal HTTP qualification at
`~/.cache/ds41-runs/decode17-normal-split5-q2/` is now running q2, split5,
exact direct scoring, strict speculation, active expert promotion and the
unchanged codecs. It also includes the faster native-source SHA256 path.
Completion still requires measured cold prefill >=500 TPS and sustained cold
and continued decode >=17 TPS; no completion notification has been sent.

## Combined normal result: improved, still short

The split5 q2 qualification completed with GDB exit0, normal expert promotion,
retained continuation and zero swap. Evidence:
`~/.cache/ds41-runs/decode17-normal-split5-q2/results.json`.

| Request | Prior normal q2 TPS | Combined TPS | Gain | Further decode gain for 17 TPS |
| --- | ---: | ---: | ---: | ---: |
| Cold-prompt sustained decode | 12.608 | 14.011 | 11.1% | 21.3% |
| Continued sustained decode | 11.290 | 12.618 | 11.8% | 34.7% |
| Cold 65,536-token prefill | 496.895 | 495.192 | -0.34% | 0.97% for 500 TPS |

Cold prefill took132.3445s; decode took9.0644s/127 post-prefill tokens and
4.9930s/63 continuation tokens. Acceptance was76.39%/61.54%. The owner published
102 versions, with98 hot versions and1.861GB hot payload, without load failures.
These are combined changes with different adaptive rosters, not an isolated
causal measurement of split attention or hashing. The hashing CPU improvement
has **not** established a prefill wall-time improvement.

A subsequent attention experiment reduced shared memory and doubled measured
CTA residency, but failed to improve useful time; larger partition counts also
gave no material benefit. Both were rejected. See
[the controlled occupancy screen](paged-attention-folded-lds-screen.md).
A native-expert dot2 prototype was initially much slower; binary inspection
found an unintended49KiB shared-memory allocation from dynamically indexed
thread-local arrays. Scalarization and producer-side activation decoding removed
that defect, but the repaired q3 native path still measured2.349ms versus2.047ms
for the reference. The mixed path was also slightly slower. This prototype is
closed without integrating its kernels; see
[the resource audit](native-fp4-dot2-resource-audit.md).

## Normal q3 with the optional draft shortlist

The rebuilt production-head oracle passed distinct ordered IDs, cache reuse and
mode changes, confidence/margin fallback, and actual captured q2/q3/q5 chains.
The strict-only policy test covers all64 mode-exclusion combinations. The
production component measured6.37ms for the full head versus2.10ms with1024
candidates (4.27ms saved). Markov bias contributes before candidate selection
and during BF16 reranking. A multi-depth scratch-view lifetime bug was fixed
with independent4-byte token outputs before full-model qualification.

The subsequent normal HTTP run completed cleanly with32 post-timing captures:
`~/.cache/ds41-runs/decode17-normal-split5-draft1024-q3/`.

| Request | Sustained decode TPS | Further gain needed for17TPS |
| --- | ---: | ---: |
| Cold65,536-token prompt,128 outputs | 13.752 | 23.6% |
| Cached continuation,64 outputs | 14.169 | 20.0% |

Cold prefill was495.212TPS (132.3392s); it still needs0.97% for500TPS. Strict
acceptance was56.30% and61.82%. Executed-call diagnostics prove the1024-candidate
head ran in serving; direct scoring also ran. Swap remainedzero and expert
promotion remained active. Captures are excluded from timed rates. Different
adaptive rosters and proposal streams prevent attributing the entire gain to
one component. No completion notification has been sent.

The32-capture batch oracle will compare the64 actually observed q3 proposals
against the production full BF16-plus-Markov head, conditioned on recorded
previous IDs. This measures draft recall and performance, not final-model
quality: strict target verification remains responsible for emitted tokens.

## Bounded arena and resident ownership prerequisites

The next experiments target allocator churn and safe replay ownership rather
than further small FFN tuning. A two-region scratch arena is being tested within
the existing admitted pool budget. Transient scratch can be reused after its
last owner retires; retained quantization memos occupy a separate region until
the next graph boundary. It remains opt-in and has no measured serving gain yet.
The qualifier now records an explicit `--admitted-arena` setting.

Resident ownership acquisition is integrated as an unused, opt-in API. It
retains the physically resident baseline groups and published expert versions
without freezing adaptive publication. The independent root CPU test initially
exposed a fixture race: logical missing-group publication precedes destruction
of the worker's temporary owner outside the mutex. The fixture now waits for
both events and passes; the agent also ran100 repetitions. No production
lifetime semantics changed. GPU completion-event integration and graph capture
remain unqualified, so this prerequisite is not credited with a speed gain.

## Normal q4 after removing unused MXFP8 producer memos

The normal HTTP qualification completed cleanly using the legacy allocator,
strict target verification, split5 attention, direct indexer and1024 draft
candidates. See [the compact result](measurements/decode17-q4-normal-2026-10-23.json).

| Request | Sustained decode TPS | Gain still needed for17TPS | Draft acceptance |
| --- | ---: | ---: | ---: |
| Cold65,536-token prompt,128 outputs | 13.533 | 25.6% | 54.93% |
| Cached continuation,64 outputs | 18.008 | Target cleared | 80.00% |

Prefill was490.774TPS (133.5359s), requiring1.88% improvement to500TPS.
Continuation reused65,663 cached tokens and prefilled9 new tokens. Adaptive
publication remained enabled (94 publications,86 hot versions, no load
failures); process swap waszero and GDB shutdown clean. Different proposal
streams and adaptive rosters prevent treating this as an isolated causal
comparison against q3. The continuation result does not satisfy the cold
decode gate or the joint goal.

Arena attempts before this run failed during warmup and prefill and produced
no throughput results. Small tests identified an unused Q8 producer allocation
before native MXFP8 and then transient tail fragmentation across grouped
GEMMs. The unused producer is fixed and tested exactly. The bounded tail-reuse
fix passes CPU tests and is undergoing actual grouped-matrix GPU validation;
the full arena qualification was pending at that point; the completed follow-up is below.


## Completed normal q4 arena qualification: prefill passes, decode remains short

The unprofiled run at `~/.cache/ds41-runs/decode17-normal-arena-fixed-q4-final/`
completed all HTTP requests and clean GDB shutdown (exit0). Its recorded source
is f6a9faf with a clean worktree. [Compact evidence](measurements/decode17-q4-arena-normal-2026-10-23.json)
includes the exact configuration, artifact SHA256 values and current-file hash verification.

| Request | Sustained decode TPS | Draft acceptance |
| --- | ---: | ---: |
| Cold65,536-token prompt,128 outputs |12.1663|42.515%|
| Cached continuation,64 outputs |16.7193|71.186%|

Complete uncached prefill was512.3486TPS (127.9129s), clearing500TPS.
Sustained decode excludes the first prefill-produced output. Both decode samples
remain below17TPS, so `target_met=false`; the joint goal is still open.
Continuation retained65,663 cached tokens and prefilled9 new tokens. Adaptive
publication remained active:88 publications,85 hot versions,1,616,855,040 hot bytes,
and zero load failures. Process swap waszero at readiness and completion.

This uses fixedq4, strict ratio1.0 acceptance, exact indexer, direct paged scoring,
HEAD1/split5 attention,1024 greedy draft candidates, reference linear arithmetic,
inputRMS0, referenceQAT0 and the admitted arena enabled. Near-tie acceptance,
acceptance audit and expert freezing remain disabled. All four recorded binary/
library SHA256 values match the artifacts checked after completion. The run is
headline-eligible, with a passing functionality gate and failing decode gate.
Different acceptance streams and adaptive rosters prevent attributing a causal
speedup or slowdown to the arena by comparison with the legacy-allocator run.

## Normal q3 replay attempt: eager fallback only

The unprofiled normal HTTP run at
`~/.cache/ds41-runs/decode17-normal-eager-replay-q3-v1/` completed all requests
with GDB exit0 and functionality passed. It ran from clean source67db478,
2026-10-23T15:32:23.596195Z through15:39:55.106425Z.
[Compact evidence](measurements/decode17-q3-replay-fallback-normal-2026-10-23.json)
records exact case clocks, configuration, artifact hashes and ownership evidence.

| Request | Sustained decode TPS | Draft acceptance |
| --- | ---: | ---: |
| Cold65,536-token prompt,128 outputs |14.3263|61.947%|
| Cached continuation,64 outputs |11.8208|45.455%|

Complete uncached prefill was508.6015TPS, above500TPS. Both decode requests
remain below17TPS, so the joint target is false. Continuation reused65,663
cached tokens and prefilled9 new tokens. Normal adaptive publication remained
active:97 publications,86 hot versions,1,616,855,040 hot bytes and zero load
failures. Readiness/completion process swap waszero. All four recorded executable/
library SHA256 values match the artifacts checked after completion.

**No HIP replay executed in this run.** Although the optional flag was1,
the terminal backend summary reports captures0, replays0, warmups26,
key_misses115 and fallbacks89, with6936 graph nodes and last fallback
`signature_admission`. Logs show pinned metadata allocation denials requesting
4,879,424 or4,941,824 bytes while held metadata was about11,891,296 bytes
against a16,773,120-byte capacity. The admitted metadata pool refused the large
signature allocation; the optional mechanism preserved serving through eager
fallback. These timings therefore do not demonstrate any replay speedup.

The strict configuration was fixedq3, ratio1.0 acceptance, exact indexer,
direct paged scoring, HEAD1/split5 attention,1024 greedy draft candidates,
reference linear1, inputRMS0, referenceQAT0, map buckets1 and arena1.
Acceptance audit, adaptive/confidence width and expert freezing wereoff.
The run is unprofiled/headline-eligible but fails the decode gate. Different
acceptance streams and adaptive rosters prevent attributing a causal gain to
this configuration versus earlier runs. Signature footprint/cache corrections
need separate tests and an actual capture/replay count before qualification.

## Normal q3 replay v2: actual replay executes, target remains unmet

The compact exact signature and two-entry cache completed normal qualification
at `~/.cache/ds41-runs/decode17-normal-eager-replay-q3-v2/`, from clean5595c7e,
2026-10-23T15:50:15.114401Z–15:57:44.635399Z. Functionality passed, GDB exited0,
and the unprofiled run is headline-eligible. [Compact evidence](measurements/decode17-q3-replay-v2-normal-2026-10-23.json)
records exact clocks, strict configuration and verified artifact hashes.

Complete uncached prefill was512.7387TPS; sustained decode was13.9167TPS cold
and12.4819TPS continued. Both decode gates still fail17TPS. Unlike v1, actual
HIP replay executed:6 captures,86 replays,23 warmups/key misses and0 fallbacks
across115 eligible invocations. The last graph had6936 nodes. This validates
execution of the optional path, not attainment of the campaign goal.

Continuation reused65,663 cached tokens and prefilled9 new tokens. Normal
adaptive publication remained active:94 publications,87 hot versions,
1,635,655,680 hot bytes and0 load failures; process swap was0 at readiness and
completion. Fixedq3, strict ratio1 acceptance, exact indexer/direct scoring,
HEAD1/split5,1024 greedy draft candidates, reference linear1/RMS0/QAT0,
map buckets1, arena1 and replay1 were retained. Cold/continued acceptance was
59.483%/48.438%. Different proposal streams and adaptive rosters prevent
attributing an isolated causal speed gain or regression to replay. The goal
remains open; no completion notification is warranted.
