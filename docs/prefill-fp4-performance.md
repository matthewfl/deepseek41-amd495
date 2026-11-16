# Adaptive FP4 prefill performance investigation — historical log

The investigation below is archived. For the completed scheduling correction, current measurements and precision caveats, see [the November 16 wrap-up](performance-wrapup-2026-11-16.md). Process IDs and queued work below describe the earlier investigation, not current jobs.

Historical goal: exceed 500 uncached prefill tokens/s while more than 50% of routed expert selections use native FP4, on sequences through 128K context. Measure the two properties over the same prefill interval; a historical whole-session precision share is insufficient.

## Archived status before the wrap-up

The joint goal is **not met**. The clean, exclusive, uncached128K benchmark
measured **307.9207 TPS with at least50.8273% native FP4 routing**
(`live-demand-warm128k/result.json`). It requires more than1.624x throughput,
or38.42% less prefill time. The conservative precision calculation excludes
up to480 native selections from its two output tokens. Activation precision
and balanced power mode are unchanged.

The engine had already measured506.34TPS on an older four-prompt64K suite
(one active request at a time; `docs/benchmarks.md`). That suite lacks the
paired >50% native FP4 qualification. The58.34TPS initial measurement in this
investigation was a later128-row admission failure, not the engine's previous
best. Recovery from that failure must not be described as a fivefold gain over
the previous best engine performance. No improvement over the older506TPS
result has yet been demonstrated under the new precision/context requirements.

| Evidence | Prefill TPS | Conservative FP4 share | Status |
|---|---:|---:|---|
| Warm128K, validated previous runtime |307.92|50.827%|Precision passes; throughput fails|
| Warm16K, prior qualified-precision run |334.79|50.32%|Precision passes; throughput fails|
| First interval candidate, cold16K |314.08|2.108%|Proof rejected; existing broad path ran|
| Partial-pool fix, cold16K |—|—|Topology guard rejected before allocation|
| Norm-parity candidate |—|—|Initializing; fresh16K then128K diagnostic queued|

The currently starting service is **PID1815070**; deployment hash and rollback
binary are recorded in `static-norm-deployment.json`. The candidate includes
request-scoped exact interval admission, dynamic physical-page sizing and
F32 norm mirror descriptor parity. Its small executor regression, descriptor
regression and six live-launch-policy metadata cases pass. All550 captured
attention tensor facts agree after the three norm roots receive the external
owner marking added by the fix. No new real-model TPS gain is established.
The control files are `static-norm-smoke-status.json` and
`static-norm-followup-status.json`; the followup launches only after successful
smoke execution and complete interval proofs.

The standalone metadata policy still omits eight backend defaults installed
in-process, which `/proc/PID/environ` does not expose. The graph parity review
separates those policy-header entries from tensor facts. Production sizing
and execution share the same process policy; the candidate HTTP test remains
the required check. Chronological sections below retain earlier deployments
and negative results; their PIDs are historical.

The next kernel investigation is a measured SMALL-expert wave imbalance:
complete traced waves can perform weight/LDS work while issuing no WMMA.
A four-wave specialization for experts with at most32 routed columns is
being prepared in an isolated worktree. No candidate kernel is selected yet.
The full-grid instruction capture was truncated; only verified complete waves
may inform the hypothesis. The unchanged current kernel's independent-payload
projection harness passes output and CPU-reference checks. Source6d667658;
artifacts under `small-iq2-att-projection/`.

## Next material change: fund the actual quantum

The clean128K run exposes real funding failures rather than stale-history
selection: the14,458,359,808-byte bank cannot admit an8K-row proof needing
15,065,001,984 bytes at24,576 history (+606,642,176). Later proofs require
16,216,403,968 bytes at40,960 and20,589,031,424 at57,344. The initial request
had only220,082,176 bytes of optional headroom. Raising a scalar limit would
therefore violate the existing memory policy.

A source-backed opportunity is the serial owner's all-temporary tensor sum.
The existing text8K sizing receipt reports15,396,372,480 bytes for that shared
phase bound versus10,746,036,224 bytes for the attention allocator peak, a
4,650,336,256-byte difference. FFN's actual arena is2,215,190,144 bytes.
Attention and FFN already fence and reuse a shared arena; treating them as
simultaneous allocations is not the missing optimization. Source: sizing in
`deepseek4_graph.cpp`, runtime `serialSharedArena`, and artifact
`prefill-owners-128k-8192-images0.json` (its context field describes the configured
460800-token capacity, not a completed input benchmark).

Journal reconstruction of the clean128K run found three explicit prefill retry
intervals totaling6.542s out of425.6681s of measured prefill (about1.54%). Two
additional retries belong to the two-token decode tail. Eliminating these waits
alone cannot provide the required1.624x throughput; the intended gain must come
from larger actual matrix batches. The1st8K-row quantum includes a subsequent
retry, so its journal duration is not a controlled8K-versus4K kernel comparison.
Artifact: `live-demand-warm128k-journal-analysis.json`.

The reusable preallocation guard is integrated and passes the registered CMake
build and a GDB CPU run. Tests cover chunked and canonical allocation, real
multi-chunk backing, rejection before first allocation, rejected growth preserving
old backing, and rejection when retained storage exceeds new authority. This is
an allocation primitive, not interval execution authority; request identity and
complete owner funding still require integration. The first CMake build caught
a missing test include prefix, corrected before the passing run.

The concrete-interval API and stager receipt propagation are now integrated.
The full server integration build passed before the final runtime graph guards;
this executable is not deployed or performance-qualified. Engram's borrowed
arena runner now validates its receipt and capacity before allocation, uploads
or compute; the registered Engram/arena CPU tests pass in0.08s. Source review
preserved an important resume invariant: the actual quantum endpoint remains
the causal-cone and feature-capture endpoint. Full prompt length is a separate
identity field; using it as the cone endpoint could prune features required by
intermediate resume checkpoints. Scoped receipts never change global admitted
row/history authority. Request-scoped asynchronous owner admission is now integrated; its first version
requires the exact complete floor to fit the already funded bank and retains
the broad fallback otherwise. The full server/permit-target integration build
passes, and the three registered permit, Engram and arena CPU tests pass in0.10s.
Runtime topology matching remains under development before small GPU and serving
qualification. Independent review caught the need to represent every Engram
chunk and remainder topology, rather than only the first full-size chunk.
No throughput improvement has been measured from these changes.

This difference is not yet reclaimable funding. The broad proof covers interior
shapes using monotonic individual tensor dimensions; best-fit allocator holes
make a sampled peak insufficient to prove every interior shape. The planned
implementation instead sizes each actual quantum's layers and causal slices,
uses matching sizing/runtime allocator policy, binds the proof to its schedule
and topology, and funds the complete owner union before allocation. Host, kernel,
MTP and retained cache owners remain charged. Unproven cases keep the existing
conservative path. CPU tests precede small GPU allocation checks and a fresh
paired128K throughput/precision measurement. No speedup is claimed yet.

## Earlier demand-paged baseline

The joint serving target remains unmet. Corrected loader commit`e82209d9` runs
as PID1783816. The first clean fresh16K test completed at **377.87TPS with a
conservative>=3.25% FP4 share**, using4096-row batches. This is a cold adaptation
sample: both gates fail. It is not a controlled speedup comparison to the earlier
201.99TPS/7.37% sample, although actual batch size increased512→4096. Artifact:
`demand-paged-cold-16k/result.json`.

The actual startup receipt reduced canonical paged allowance5.919GB→0.126GB
and initially admitted8192 rows. Fresh physical re-admission after weight load
selected4096 rows and a9.010GB bank at30.735GB available. Thus the metadata-only
8192 selection did not survive the loaded footprint. No context or activation
precision was changed. The separate instrumented diagnostic16K completed at345.07TPS and a
conservative>=23.80% FP4 share. It cannot certify clean throughput.

The first deployment had a real loader-order defect: it tested the selected
history before selection populated that field and silently retained the full
KV reserve. That startup was stopped before any request. The corrected loader
derives initial history from complete candidate receipts before selection;
the shared-history regression passes and an explicit startup log now exposes
the exact allowance. Artifact:`demand-paged-loader-order-startup-receipt.json`.

The GDB GPU lifecycle fixture passed(exit0), covering funded growth/shrink,
retained prefixes, four-slot geometry, pre-admission and central control retries,
and cancelled unfunded admission preserving the previous owners. CPU geometry/
migration checks pass normally and withASAN/UBSAN. The first GPU attempts had an
incomplete fixture activity handle; that initialization was fixed, and the
speculative production reorder was reverted before the passing run. Those
attempts are not evidence of a production admission defect. Artifacts:
`demand-paged-gpu-{gdb.log,receipt.json}`, `demand-paged-cpu-evidence/`,
`demand-paged-deployment.json` and `demand-paged-build.log`.

The implementation funds full old-plus-new KV migration before allocation,
retains the owner freeze through copying/fencing, then updates the steady KV
allowance after old storage retires. Cancellation, bounded unfunded retries,
regular idle shrinking and cached/asynchronous proof rebasing are included.
Physical context/concurrency limits and activation precision are unchanged.

A subsequent clean warmed16K check measured **316.06TPS at>=42.45% FP4**,
with4096-row batches in both bulk quanta. Both gates still fail. The counter
interval contains exactly one fresh request and subtracts the maximum possible
decode contribution. Native residency declined666→647 during adaptation; no
inference demand loading or missing groups was reported. This is not a controlled
comparison isolating precision: background preparation and residency changed.
Artifact:`demand-paged-warm-check-16k/result.json`. More native residency alone
must not be assumed to improve TPS.

The next clean32K check completed at **267.01TPS with>=45.83% FP4**. All
four8192-token scheduling quanta used3072-row execution after8192/4096 funding
fallbacks. Its128.62-second client wall interval includes admission and counter
settling; TPS is the benchmark's prefill interval. Both gates fail, and this is
not a precision-controlled comparison to16K. Artifact:
`demand-paged-warm-check-32k/result.json`.

The narrow resize API is committed as`341d360b`; CPU guards pass and backend/
fixture host-only HIP syntax checks passed. Actual GPU resize execution now passes both the bounded eager-pool and
two-region arena fixtures under GDB (exit0, about1.42 seconds each). They test
real backing retirement/refill, grow/shrink, stale limits, live allocation and
empty-but-active graph scopes. Artifacts:`demand-kernel-api-gpu-receipt.json`
and`demand-kernel-two-region-receipt.json`. Production admission integration
and end-to-end performance verification are still pending. Independent review found
that completed Q8 memo allocations need explicit retirement at the fenced
resize boundary, otherwise repeated owner-draining responses can stall growth.
This is a required regression case, not a deployed runtime fix yet.

### Profile findings and demand-funded scratch follow-up

The completed diagnostic contains a10.228-second trace window with9.729 seconds
of GPU kernel execution (95.12% busy). Dispatch-marker attribution assigns
3.823 seconds (39.29%) to routed expert FFN,2.999 seconds (30.82%) to linear
matrix operations, and1.794 seconds (18.44%) to attention. These use the same
summed GPU-time denominator; they are not whole-request wall-time percentages.
The trace is `demand-paged-profiled-16k-snapshot/`; diagnostic result is
`demand-paged-profiled-16k/result.json`. No qualifying128K result exists.

The linear total includes one398.744-ms attention output projection GEMM
outlier; comparable calls have a20.24-ms median. Do not project that outlier
onto every layer. The current MXFP8 linear path dequantizes exactly to BF16 and
uses rocBLAS default GEMM with F32 accumulation. An exact-shape hipBLASLt
comparison is a potential library experiment, not an established speedup.

Compact IQ2 gate/up and Q2_K down kernels account for77.87% of routed FFN
GPU time in this window; native FP4 accounts for15.37%. Route fraction and
runtime fraction are different quantities. The384 experts receive a mean64
routes per4096-row call, but per-expert occupancy was not captured: this mean
is not proof of padding waste. Controlled earlier4096-to8192-row replay gives
1.229x rows/s, not2x.

An idle live snapshot (`workspace-followup-live.json`) shows11.040GB workspace
capacity,2.834GB physical workspace and8.206GB unallocated allowance. Memory
admission still protects that unallocated allowance, leaving only0.094GB
optional headroom with16.897GB host availability and zero process swap.
The8.206GB is the whole bank's unused allowance, **not** all kernel scratch.
The configured-history kernel limit is separately about2.290GB. Reducing a
scalar reserve alone would permit unsafe overcommit on the next request.

Vision weights are already lazy and text startup carries no encoder allowance.
Paged KV funding now follows admitted history, preserving configured slots and
context limits. Kernel scratch still binds an immutable startup ceiling:
`configure_mandatory_workspace()` rejects changed limits, operating proofs
normalize to that ceiling, and asynchronous proofs reject larger ones. The next
coherent change needs an idle-owner pool resize plus funded graph/history
transitions and proof-cache rebasing. Unused slots should retain bookkeeping,
not dedicated worst-case scratch; serialized execution should share scratch.
Growth must be admitted before allocations, and shrinking must wait for owners
and GPU work to retire. No production scratch-resize change is deployed yet.

### Demand-funded kernel scratch deployment

Commit`944b3044` replaces the fixed configured-history scratch ceiling with
complete per-shape requirements. Startup selects the warm tier's own pool;
text proofs omit image-only kernel scratch without dropping vision descriptors.
Cached and asynchronous receipts retain raw requirements. The execution owner
normalizes them against the installed policy, funds the bank, retires graph and
completed memo borrowers, installs the trimmed lazy pool and publishes geometry
before releasing its allocation freeze. Pressure shrinking and cancellation
retain that same authority ordering. A committed row fallback also limits the
request-owned future forecast to its viable row class; the next forecast owner
resets that limit.

The canonical server/probe/lifecycle build passes. The actual backend lifecycle
fixture passes under GDB (exit0,1.17 seconds), covering grow, immutable late
receipts, same-geometry larger policy, explicit shrink, cancellation and missing
fallback freeze retention. Artifact:`demand-kernel-integration-gpu-receipt.json`.
The low-level pool and two-region arena tests also pass as recorded above.
A dedicated retained-Q8-memo regression is committed as`e37c8f75`; its actual
GPU execution is pending (test-only build can run while the server loads);
the production handoff explicitly retires completed memos already.

The binary is deployed and PID1788348 is loading the model. Its warm8192-row,
8192-history metadata receipt now funds674160640 bytes of kernel scratch,
versus the old2290434048-byte configured-history union:1616273408 bytes of
upfront allowance are deferred. This is not a measured physical peak or TPS
improvement. Artifact:`demand-kernel-startup-receipt.json`. Root independently
compiled and passed the startup CPU regression. Physical readmission, actual
request batches and paired TPS/FP4 results remain unverified for this process.
The identity-checked`run-demand-kernel-seed.py` waits for this process's ready
state before launching one fresh16K qualification; startup observation timeout
must not trigger a blind restart. Artifact:`demand-kernel-deployment.json`. Previous measurements
belong to PID1783816 and must not be relabeled as results of this change.

### First demand-kernel serving result

PID1788348 completed fresh16K at **423.26TPS with>=2.09% FP4**. Both scheduling
quanta executed8192-row batches. Physical startup admission retained8192 rows
at32.510GB available, rather than the prior process's4096-row fallback. The
request grew its bank13.566→14.142GB; decode then selected4096 rows at32K history
without increasing the retained bank. Artifact:`demand-kernel-cold-16k/result.json`.
This cold adaptation sample fails both gates and is not a controlled comparison
isolating the pool change or FP4 precision. There is still no qualified128K run.

At the first idle follow-up,77 native experts were resident and no missing groups
or inference demand waits were recorded. The bank had1.203GB physical storage
and12.939GB unused allowance; optional headroom was only0.131GB. Idle capacity
retention still constrains promotions. Next evidence must establish actual
baseline retirement/native route growth, not merely wait for a count to rise.
The unused allowance cannot be discarded while the next execution still relies
on it; smaller fallback admission or a funded re-expansion is required.

### Warmed route share and geometry regression investigation

A fresh warmed16K request measured **356.62TPS with>=33.61% FP4**. Both bulk
quanta used4096 rows, despite the14.142GB bank remaining unchanged. Native
residency was403 before the request and418 afterward. Artifact:
`demand-kernel-warm-16k/result.json`. Neither gate passes. This cannot isolate
FP4's speed effect: its execution batch differs from the cold8192-row sample.

The prior request's decode raised admitted history to32K with4096 rows. Source
inspection finds optional row recovery requires a proof covering the larger of
current demand and that retained history. Thus an existing16K/8192-row proof
may fit the retained bank while32K/8192 does not. The review confirms this
admitted-history coupling. It also corrects the initial pressure suspicion:
`pressure_requires_idle_cache_spill()` explicitly excludes reserve-only pressure
unless workspace materialization is active; zero-PSI recovery alone does not
veto ordinary discovery. Preserve that gate. The correction under development
will use current caller and canonical live-peer demands rather than completed
decode history when selecting a funded optional row upgrade. Any correction must preserve other active streams' bounds and
normal readmission for genuinely longer work; no unsafe history truncation or
pool reduction is justified by the smaller benchmark.

The bounded idle observer completed606 seconds of measurements: native142→374,
actual original retirement2.528→10.590GB. Preparation continued afterward.
Read-only policy review confirms independent cold-pair replacement; no funding
stall or missing proactive demotion mechanism was found. Current seed locality
needs about875 ideally chosen native experts for50% route coverage (16.45GB
native payload). That estimate is not measured future routing. Observation:
`demand-kernel-native-observations.jsonl`.

### Funded bulk row recovery fix, built but not deployed

Commit`539d622b` aggregates the caller, in-flight transaction and current canonical
live-peer demand. Recovery/discovery/forecast no longer force the historical
admitted maximum. It retains the bank and installed pool, graph fence, owner
freeze and all readiness checks. Completed decode history can therefore yield
to a fully funded16K/8192-row profile; active longer peers still veto that change.
Unfinished staging readmits separately; completed gathered tails remain covered.
Independent read-only review found no remaining concrete blocker.

The canonical server and both regressions build. The actual GPU row lifecycle
passes under GDB, including peer veto and completed-memo retirement (exit0,
1.68 seconds). The CPU engine fixture passes under GDB, including canonical
prefill peers, unfinished staging, completed tails and retirement. Artifacts:
`live-demand-recovery-gpu-receipt.json`, `live-demand-recovery-cpu-fixed-gdb.log`.
The first build exposed a test enum typo; the first CPU execution exposed a
missing CPU backend in the fixture destructor. Commit`624ad957` fixes both.
Those failed fixture attempts are retained and are not production defects.

PID1788348 still runs`944b3044`: this row-recovery change is **not deployed** and
has no serving TPS result yet. Keep its background preparation while the next
attention experiment is prepared, then batch the validated changes into one
restart rather than repeatedly discarding the warmed expert placement.

### Exact-shape BF16 library comparison

The three dominant projection shapes were tested with random BF16 inputs,
F32 accumulation and BF16 outputs. The current hipBLAS/rocBLAS default beat all
eight returned hipBLASLt heuristics in each shape. No runtime library switch is
justified by this experiment. This is a bounded heuristic screen, not exhaustive
autotuning or proof that all library solutions are inferior.

| Projection | M × N × K; batches | Default initial / tail ms | Best of8 Lt ms | Default tail useful TF/s | BF16→F32 output ms |
|---|---|---:|---:|---:|---:|
| Output B |5120×4096×8192;1|20.83 /16.99|23.91|20.22|0.668|
| Q B |32768×4096×1280;1|20.35 /14.65|20.70|23.45|4.255|
| Grouped output A |1024×4096×4096;8|19.37 /18.63|33.64|14.76|1.052|

Grouped B uses the runtime's interleaved layout (leading dimension8K, batch
strideK), rather than a contiguous surrogate. Initial-to-tail default drift is
material, particularly Q B; both measurements are retained. Useful TF/s counts
only2MNK per batch divided by GEMM time; it is not measured instruction issue,
physical DDR bandwidth or an advertised INT8 TOPS comparison. Conversion is
separate from GEMM and does not include full graph packing/dequantization costs.

Full-output NMSE of the best Lt cases versus the default was2.49e-8,2.50e-9
and1.16e-8 respectively. Sampled CPU FP64 dot products rounded to BF16 also
passed; these validate the probe, not model quantization quality. An initial
logging issue rounded small errors to0.00 after library formatting changed;
`61274294` forces sufficient precision and both affected shapes were rerun.
Use`bf16-gemm-library-comparison.json` and its referenced precise logs.

Tests preserved the loaded model: the idle server retained the shared GPU lease
while all27 threads were group-stopped; the controller required five consecutive
zero-busy samples before launching one isolated child, then resumed the same
PID. A separate watchdog kills a lingering probe before resuming. Probe pauses
were approximately3.6–6.4 seconds, not concurrent server execution or a reload.
One drain check refused execution and resumed without a sample; its receipt is
retained. This operational method is benchmark tooling, not serving scheduling.

The completed-Q8-memo GPU regression now also passes under GDB with production
executor defaults (`demand-kernel-memo-gpu-defaults-receipt.json`, exit0).
An earlier attempt omitted those defaults and failed provider binding before
memo construction; it does not demonstrate a production memo-retirement bug.
The passing fixture first confirms direct resize rejects the real retained memo,
then confirms production admission retires it and completes the transition.

### Streaming attention resource hypothesis: rejected by timing

The actual streaming WMMA kernel was screened independently with D512/H64,
512 selected compressed entries plus128 raw entries, a fragmented row map and
explicit4:1 history compression. Baseline two head groups/sixteen waves uses
33792B LDS; one group/eight waves uses25408B and no private memory. The two-group/
eight-wave option has132B private memory and was excluded before GPU timing.
These static resources suggested an occupancy experiment, not a proven stall.

| Queries / logical history | Baseline2/16 median ms | Candidate1/8 median ms | Candidate slowdown |
|---|---:|---:|---:|
|4096 /16384|97.66|118.39|21.2%|
|8192 /131072|247.20|307.28|24.3%|

Each arm has six raw event samples in three ABBA blocks. Nine sampled token/head
pairs pass the FP64 oracle and show candidate/reference NMSE below9e-15; this is
not full-tensor or whole-model quality qualification. Neither arm includes
indexer selection, RoPE, staging or an entire model. Smaller resources did not
translate into speed: the experiment does not justify changing the default.
Additional KV loads/reduced reuse are a plausible cost, but no hardware stall
or physical DDR counter was collected to establish the cause. Artifacts:
`attention-resource-comparison.json` and its raw logs/receipts. Each isolated
probe completed in4.49 or9.29 seconds using the quiesced-server protocol, then
resumed the same loaded server. Source/reproducer:`3377d554`.

### Pre-deployment diagnosis

The corrected server is live as PID1777387 with scheduler forecast,
text/image phase separation and deferred dormant-encoder accounting. Startup
successfully admitted4096 rows, but the fresh16K request fell back to512 rows
when its larger-history workspace could not be funded. It measured201.99TPS
with a conservative7.37% FP4 share: neither gate passes.

The subsequent128K diagnostic was deliberately cancelled after roughly four
minutes because it still used512-row batches. It is not a valid throughput
qualification. Its forecast was active (14.81GB), and baseline retirement did
progress: covered groups28→57, actual original bytes retired1.135GB. Preparation
was spending much of its limited foreground throughput on pressure demotions;
all60 native versions had been demoted by cancellation. This is a funding and
adaptation problem, not evidence against the larger-batch kernel opportunity.
The next step is bounded idle preparation with observed retirement and native
admission, followed by a short geometry check before another long request.
No user/root action is required. The vision encoder remains unloaded, with
zero encoder workspace reservation; first-image admission stays mandatory.

A subsequent bounded idle observation continued freeing original storage, without
missing groups or demand waits. A metadata-only128K/4096-row proof using the live
LUCE flags gives a14.169GB text execution allowance after removing the absent
encoder and normalizing to the installed2.290GB kernel pool. Adding the current
6.350GB fixed allowance requires20.519GB bank capacity,5.716GB above the current
14.803GB bank. These are admission bounds, not measured resident peaks.

The fixed allowance includes5.919GB for the full configured paged pool, although
physical adaptive KV already starts smaller and grows. Demand-driven funding of
that allowance is therefore a material architecture direction. It must fund the
old-plus-new migration peak, preserve prefix/page ownership, and rebase cached
proofs; dropping the bound without these changes would be incorrect. This change
is now deployed as described above; no serving speedup is established yet.

Current cumulative route observations need the840 most-used experts to cover
more than50% of selections (1043 for55%). This ideal placement estimate includes
the cancelled diagnostic and is not a prospective FP4 qualification. Artifact:
`demand-funding-analysis.json`.

An additional policy regression reproduces a separate throughput trap: funding
retry used to jump8192→512, and proof discovery omitted intermediate classes.
Commit`a5e06a9c` adds the shared8192→4096→3072→2048→512→256→128 ladder (the
previous<=2048 behavior remains). The old policy fails the4096 fallback assertion;
the corrected CPU fixture passes. Backend proof-discovery integration was
combined with the demand-funded KV change for this deployment. This is a sizing
preference only: each candidate still needs a complete proof and real funding.
Artifacts:`row-ladder-{red,green}*`. No live speedup is claimed from this test.

Controlled FFN replay shows **1.82x rows/s** at8192vs2048, with fixed weights and
common input/route prefixes and zero BF16 batch-reference NMSE. This is not a
network TPS result. The small IQ2 selector gives only about3% full-FFN gain and
is not the main direction or a deployed production change.

An actual scheduler/backend regression now demonstrates and fixes a funding
ordering bug: mandatory next-quantum history growth clears the optional full
prompt forecast. Refreshing request/generation ownership after arbitration
restores the still-owned promise before ready inference resumes. The negative
control fails at the forecast-reservation assertion; the corrected fixture
passes underGDB. This changes no executable geometry or physical funding rule.
Artifacts: `forecast-ordering-{red,green}-gdb.log` and
`forecast-ordering-regression-receipts.json`; commit`07a82a22`.

A metadata diagnostic finds a large vision/text workspace difference:

|128K history,8192 rows, no draft capture|Native owner bound (GB)|Host bound (GB)|Attention bound (GB)|Attention allocator arena (GB)|
|---|---:|---:|---:|---:|
|Vision descriptor/topology enabled|36.086|5.214|32.323|15.582|
|Vision descriptor/topology disabled|19.159|0.445|15.396|10.746|

These are metadata bounds, not measured resident high-water marks or timings.
This diagnostic also changes VL descriptor binding, so the smaller row is not
yet a valid receipt for text inference with vision weights retained. The planned
phase split keeps those weights bound and changes only the allowed graph family;
image requests must obtain the larger proof before execution. Draft capture is
absent in these diagnostics, so do not substitute their totals for full target/
draft serving admission. Artifacts:`prefill-owners-128k-*-images*.json` and
`prefill-owner-comparison-status.json`.

Source explains the gap: image masks disable maskless/direct-selection branches
and introduce full F32 masks and host staging. Separately, sum-of-all-temporary
bounds exceed allocator live arenas. Those bounds will **not** simply be
replaced with the smaller arena number: the current measured allocator and
runtime chunk policies differ, and a greedy allocator peak is not proven
monotone across unsampled shapes. Keeping the conservative lifetime contract
while separating actual text/image demand is the next scoped change.

Validated follow-up: commit`bbb43cad` keeps all40 VL biases bound while
qualifying text graph owners separately. Two CPU suites pass in0.08s and the
HIP vision/text-envelope plus actual scheduler/backend owner tests pass in0.92s.
At128K/8192 rows its full target/draft text proof has execution floor24.893GB,
prefill native18.104GB and host0.462GB (versus image46.588/35.031/5.231GB).
These standalone operating proofs include3.221GB for a potentially live encoder;
the actual phase projection releases it when no encoder owners exist.

Commit`d78c2cdc` additionally removes that allowance from initial text startup,
where the caller proves the encoder absent. It does not remove it from live-
encoder operating proofs or image admission. The CPU regression passes(0.03s),
including live/image preservation, idempotence and underflow rejection. Exact
metadata startup tiers now retain the2.290GB configured-history kernel union but
have execution floors14.621GB/8.448GB/6.411GB for8192/4096/1280 rows: each falls
by exactly3.221GB. Artifacts:`text-phase-full-proof-status.json`,
`dormant-vision-startup-tiers*`, `text-phase-{cpu,gpu}-tests.log`.

Profiling setup also has a verified correction: the runtime's legacy ROCTX
library emits no SDK marker trace in the small attach probe; preloading the SDK
ROCTX library after HIP initialization produces29 scoped marker rows. The
qualification-only drop-in now includes that preload. Preserve a snapshot
immediately after attachment: SDK finalization can replace the marker CSV with
an incomplete late range. Normal serving configuration is unchanged. Artifacts:
`roctx-runtime-hip-init-probe-receipts.json`,
`roctx-sdk-snapshot-snapshot/`. Historical kernel CSV still has15570 rows, matching
its saved analysis; missing historical marker semantics are not invented.

The sections below retain the experimental record; statements about earlier
running PIDs or pending tests are historical, not the current service state.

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

## Nonblocking discovery for history-ready prefill

At a fresh scheduler ownership boundary, pending text bulk now polls/queues preferred-row metadata proofs even when its current history fits. Discovery does not change readiness or enter a physical owner transaction. A separate optional upgrade candidate yields to mandatory growth and ready peers except on the existing bounded control turn. Publication revalidates a covering cached proof against the existing bank only, fences/releases reproducible graphs, and updates the admitted profile without resizing the bank or reclaiming experts. Shapes requiring a larger bank remain subject to normal mandatory history-growth admission; this is not an opportunistic reclaim policy.

Review caught an initial reselection error: forwarding only a discovery boolean into unrestricted mandatory growth could choose a different unfunded shape or reduce covering history. The revised path publishes only a freshly revalidated already-funded covering geometry. A model-free actual-backend cache regression covers funded1280 versus unfunded2048, protection of a longer admitted history when the bulk producer is shorter, and disappearance of funding/proofs without starting a transaction. Scheduler regressions cover ready execution with missing proofs, peer fairness and mandatory-growth priority. Server build and five focused CPU tests pass; independent read-only review finds no further concrete safety defect. These changes remain offline while server1750498 warms, so no throughput improvement is claimed yet.

## Larger-row kernel-pool barrier, isolated without model reload

The metadata-only `ds41-workspace-probe` now uses the complete startup target/draft sizing path when given a draft, including capture layers, rather than its earlier partial prefill estimate. It uses the normal default paged-pool planner; custom configured pool-token limits are outside this CLI's current scope. No weights or GPU kernels are executed. The8K/1280 proof reproduces the live execution floor7814066176B and pool415973376B; adding the unchanged fixed workspace6349881344B reproduces the live14163947520B bank exactly.

| History | Rows | Kernel pool (GB) | Bank including vision (GB) | Minimum dormant-vision text bank (GB) |
|---|---:|---:|---:|---:|
| 8192 | 1280 | 0.41597 | 14.16395 | 10.94272 |
| 131072 | 2048 | 0.46717 | 22.39399 | 19.17277 |
| 131072 | 4096 | 0.46717 | 32.12905 | 28.90782 |

GB is decimal. Text figures remove only the proved dormant-vision allowance; they do not assert physical availability, allocate full KV, or discard the retained current bank. Artifacts and full integer sizes: `metadata-workspace-matrix.json`.

Physical readmission had reduced the earlier467173376B startup pool to415973376B alongside1280-row fallback. The immutable ceiling would then exclude both larger128K proofs regardless of later expert-memory reclamation. The correction retains the previously proved pool union and adds the51200000B difference to each candidate execution floor **before** fresh physical-fit selection. It does not rebind a live pool or remove the ceiling. Boundary/overflow regression coverage, server build and six focused CPU checks pass; independent read-only review finds no concrete defect. This remains offline until the current warm measurement is captured. Larger rows still require complete per-shape proofs and sufficient admitted bank capacity; no TPS gain is yet measured.

## Warm baseline and shared-package CPU contention

After2700seconds of normal idle adaptation, the unchanged1280-row process began a fresh16K coding request with692 native experts. It measured236.87TPS and42.22% conservativeFP4, so neither gate passed. This confirms that additional FP4 residency alone is insufficient; it is not a controlled comparison of IQ1 and IQ2 kernel efficiency. Artifacts: `capacity-16k-warm/`.

The cold8K/16K hardware samples showed8–9 process CPU cores busy,97–98%GPU busy and~54W package power. A GDB stack capture identified the16 quantizer row-pool workers. A same-process8K coding A/B/B/A diagnostic temporarily restricted only those workers to two physical cores for B, then restored their exact original affinities after every case. No power setting changed.

| Case | Prefill TPS | ConservativeFP4 | Median process CPU cores | Median GPU MHz | Median package W |
|---|---:|---:|---:|---:|---:|
| A normal | 230.56 | 36.95% | 8.31 | 1488 | 53.90 |
| B restricted | 258.82 | 38.61% | 4.05 | 1701 | 53.99 |
| B restricted | 257.94 | 39.49% | 3.89 | 1653 | 54.00 |
| A normal | 231.60 | 39.99% | 8.01 | 1478 | 54.00 |

The equal-token harmonic means are231.08TPS normal and258.38TPS restricted (+11.82%). The adapting roster was not frozen; the last A still slowed despite a slightly largerFP4 share. Hardware medians cover whole HTTP qualification intervals including tokenizer/tail, not isolated kernels. There was no swap. `worker-affinity-analysis.json` records full results and successful affinity restoration. These observations support CPU/GPU package contention as an engineering concern; they do not establish a12% gain from a particular production worker policy or satisfy the target.

The production policy now chooses at most two IQ1 row workers per projection during real inference and the configured concurrency (default16) while idle. A separate inference-count scheduling hint distinguishes real foreground guards from idle-owner maintenance. It does not alter admission, cancellation, scratch reservations, weights, or activation precision. An in-flight projection can briefly retain its previous concurrency. Guard nesting/idle exclusion/unwind and explicit2-worker byte identity, cancellation/error drainage are covered; server build and six focused CPU checks pass in9.20s. Independent read-only review finds no concrete defect. This policy still needs live measurement; two workers are not identical to pinning16 threads onto two cores.

## Current matrix and blocked row publication

The deployed cef9faf6 process completed fresh untraced 8K, 16K and 32K requests at 323.12, 274.07 and 268.13 prefill TPS respectively. Conservative prefill FP4 shares were 11.94%, 4.58% and 7.55%. All retained 1280 rows. These adapting cold measurements satisfy neither goal and are not controlled comparisons against the earlier warm roster. Artifacts: `batch-8k-cold/`, `batch-16k-first/`, `batch-32k-first/`.

Metadata discovery successfully proved complete 2048-row profiles with the retained 467173376-byte kernel pool. The dormant-vision-adjusted 8K, 16K and 32K profiles fit the existing 14215147520-byte bank, but no row upgrade was published. Source inspection identifies a concrete lifecycle error: `upgrade_prefill_workspace_rows()` requires `mtp_transition_quiescent()`, whose first condition requires an active MTP transition. Neither discovery nor the optional upgrade starts that transition. Thus an ordinary history-ready request cannot publish its funded larger shape. The cached-profile selection tests do not exercise this production guard.

The correction must provide bounded owner-controlled drainage and publication, with cancellation/error cleanup, without blocking inference for expert disk loads or borrowing prospective reclamation credit. Simply deleting the guard would omit protection against outstanding background workspace loans. Add lifecycle-level regression coverage before deployment. The existing server is retained; no additional long warm-up or claim of improved TPS is warranted until publication works.

## Funded-row owner lifecycle correction

Commit `dad1ac54` routes the optional candidate through `prepare_step_workspace`, so it receives the existing scheduler producer/generation ownership, asynchronous owner drainage, supersession and cancellation handling. Its backend transaction carries an existing-bank-only policy across polls. Selection is revalidated against the actual bank, never prospective demotion credit; this policy skips physical reclamation and forbids bank growth or shrink. It still uses the normal transition gate to drain background workspace loans before publishing the complete profile. The previous standalone publication method was removed.

The new model-free GPU lifecycle test starts from an ordinary registry with no active transition and publishes 2048 rows while retaining covering history and bank capacity. It rejects an unfunded stale candidate without loading an expert, then checks cancellation cleanup and a successful subsequent upgrade. Its expert loader throws if invoked. The test passed under the exclusive GPU lock; four focused CPU tests passed in 0.14 seconds. The server was idle before replacement, and the new process is running a bounded fresh 8K/16K qualification matrix. No post-fix throughput gain is claimed until that matrix completes.

## Text topology omitted by vision-capable sizing

The next process selected 2048-row prefill, but its first 8K request failed before producing output. Runtime graph sizing requested 541216768 transient kernel bytes against the retained 467173376-byte cap. No valid post-lifecycle TPS result exists for that process. A bounded GDB capture of the live graph (`actual-pool-graphs.json`) identified the text attention graph at layer 2; this was diagnostic execution, not a throughput measurement.

The cause was a topology gap: the vision-capable envelope only evaluated symbolic image requests. Image spans disable maskless text prefill, which can select the two-pass attention workspace at exactly 1024/2048 rows. A 4096-row ceiling also omitted these internal row classes. Commit `146e14f1` unions text and image graph families when vision is supported and includes the internal two-pass row classes. It changes admission, not numerical precision or attention selection.

A two-layer metadata-only regression failed on the old envelope, then passed in under a second with transient 541216768B for both 2048 and 4096 ceilings. Seven focused CPU/GPU tests passed in 0.77s. Full metadata target/draft probes completed in 7.28s (8K/4096 rows) and 15.35s (128K/2048 rows), both reporting a complete 541560832B kernel-pool union; artifacts are `text-image-proof-*`. Probe policy uses the recorded executor defaults; other fields such as draft workspace need not equal every live override. The corrected server and fresh short qualification are running; throughput and FP4 gates remain unmet.

## Live larger rows and decode-boundary capacity regression

The corrected scratch process completed fresh 8K at278.94TPS/6.65% conservativeFP4 and16K at314.41TPS/9.65%. The16K request actually changed1280→2048rows halfway through prefill using the existing14289534976B bank. No scratch overflow occurred. These adapting cold results establish successful execution, not either goal gate or a controlled speedup.

Its final decode tokens crossed16K history. With the32K/2048 proof not yet available, mandatory growth published the cached32K/1280 shape and shrank the bank to12004478976B. That unnecessarily surrendered2285056000B during the observed quiet phase. The following history-ready prefill could not fund its larger shape from that smaller bank, so a long warm test would measure the reverted row class. Idle observation was explicitly stopped before deployment; no warm throughput result is claimed.

Commit `d0f9e160` retains the existing bank across a row fallback only if a fresh funding check has zero deficit, Linux pressure does not require release, and covering history does not decrease. A deficit arising while owners drain releases retained excess before ordinary physical materialization. It grants no growth credit. The actual backend/registry test exercises funded16K/2048→32K/1280 retention followed by32K/2048 recovery; a separately overcommitted bank promise must shrink before materialization. The loader throws if any expert read is attempted. That GPU-locked fixture and five focused CPU tests pass; independent read-only review found no concrete defect. A deficit arising specifically during an asynchronous drain is not directly injected by this fixture.

The new process is running a fresh8K/16K/repeated16K matrix. After successful short checks, bounded background adaptation precedes a fresh16K paired measurement; passing candidates advance to64K/128K. Failed performance gates lead to a separate profiled diagnostic, whose instrumented TPS cannot serve as the clean headline result. A native-expert count is only a scheduling hint; the request-wide FP4 fraction remains the qualification gate.

## Partial funding instead of an all-or-nothing release

The live d0f9e160 matrix completed8K at278.05TPS/6.79%FP4,16K at311.84TPS/9.31%, and repeated16K at275.70TPS/17.38%. The bank still fell14289534976→12004478976B at the16K→32K decode boundary, and the repeat stayed1280rows. The final memory sample after that release had2311979008B of available-minus-required headroom. This does not reveal the exact earlier decision deficit: the old path did not log it, and later frees can change availability. It does show the operational failure remains; no warm result was taken from that regressed state.

Commit `e18446e4` replaces the all-or-nothing retention predicate with a bounded fallback capacity: retain `max(proved_minimum, current_capacity - min(current_capacity, fresh_deficit))`. Real pressure or deliberately reduced covering history releases all excess. The calculation can only reduce the existing reservation; it cannot fund growth. Both pre-transition and post-drain decisions use fresh funding samples. New release logs report the decision deficit, old capacity, proved minimum and retained capacity.

Four focused CPU tests passed in0.18s. The actual owner/backend fixture also passed: an intentionally overpromised reservation released its measured8598568960B deficit rather than collapsing to the262144B minimum, then recovered the larger row shape without expert reads. This is a reservation-control test with almost no physical payload, not a claim that its large logical quota can be materialized on the GPU. Independent read-only review found no concrete safety or credit defect. A new server process is loading, with short repeat checks and bounded warm/profile qualification queued. The throughput/precision goal is still unverified.


## Partial bank retention verified in serving

The e18446e4 process completed the short matrix without a scratch overflow. Its 14.29 GB bank survived the 16K-to-32K history transition, and the scheduler published the complete 2048-row profile. The first two 16K requests each still started at 1280 rows and switched to 2048, so these are not measurements of an entirely 2048-row request.

| Fresh prompt | Prefill TPS | Conservative native FP4 share |
|---|---:|---:|
| 8K | 277.83 | 7.61% |
| 16K | 306.47 | 10.73% |
| Repeated 16K workload, fresh prefix | 302.46 | 10.67% |

Artifacts are `partial-bank-8k/`, `partial-bank-16k/`, and `partial-bank-16k-repeat/` in the qualification directory. Neither gate passes. These measurements establish lifecycle recovery, not a controlled throughput improvement.

The follow-on warm observer had exited on a JSON decode error while the short-matrix controller was rewriting its status file. Inspection confirmed the observer was absent while server PID 1762457 remained healthy. The observer now retries transient incomplete status reads within its original bounded wait. It was relaunched against the same server, preserving prepared expert tiers and the recovered batch capacity. At recovery it observed 107 native versions. It will collect a paired warm precision/throughput result and a diagnostic kernel trace if the gate fails; resident expert count itself is not a precision gate. No server restart or power-mode change was performed.


The shared trace analyzer now recognizes the source names of grouped compact GU/down and native FP4 projections as expert FFN. Previously these fell into `unknown`; activation conversion and routing are not silently included as GEMMs. Eight CPU analyzer tests pass. Reanalysis of the historical cold trace attributes 5.038 seconds to expert projection kernels and 1.406 seconds to attention out of 9.773 seconds of GPU kernel union. The artifact `cold-profile-source-families.json` preserves unknown time explicitly (2.636 seconds, including unclassified library kernels). This is source-name attribution in an old cold trace, not a new warm measurement or a dependency-derived critical path. It prepares consistent classification of the pending warm profile.


### Focused expert traffic probe preparation

`DS41_BULK_INDEPENDENT_PAYLOADS=1` adds an opt-in mode to `ds41-gpu-bulk-ffn`. Every expert receives its own device allocations containing the same differential-reference values; the default eight-payload aliased correctness fixture remains available. In bank mode the independent-address probe also removes the two artificially hot routes, retaining uniform synthetic routes. It prints the additional allocated bytes. This gives a deliberately uniform traffic case, not a claim to reproduce observed coding routes. Full-shape runs use arguments `5120 2304 ROWS`; compare identical routing at 1280, 2048 and 4096 rows.

The fixture builds successfully. A small-shape GPU differential case is registered as `ds41-gpu-bulk-independent-payloads`, but execution is pending the next planned exclusive GPU session; the live warm server was not restarted to run it. This preparation changes no production kernel or serving behavior and establishes no speedup.


## First complete-request 2048-row measurement

The same e18446e4 server, without restart, completed a fresh 16K request at **352.10 TPS with at least 19.77% native FP4 selections**. Both 8192-token scheduler quanta used 2048 rows from the start. This is the first verified full-request 2048-row measurement after the lifecycle fixes. The adapting expert mix differs from the preceding 302.46 TPS request, so this is not a controlled attribution of the gain to batch size. Artifact: `recovered-2048-clean-16k/`. Both goal gates still fail; no 128K performance claim follows.

A separate instrumented 16K request measured 342.64 TPS and at least 20.52% FP4. Its 10-second attach captured 17506 kernels spanning 10.270 seconds, with 9.900 seconds of GPU kernel union. This is occupied wall, not hardware utilization or a dependency-derived critical path. The four largest compact projections consumed 4.277 seconds: small IQ2 gate/up 1.869, small Q2 down 1.110, large IQ2 gate/up 0.786, large Q2 down 0.512. All recognized expert projection kernels totaled 5.019 seconds. The trace samples the first 16K prefill quantum, not long-context attention.

Two-pass text attention kernel names are now explicitly attributed to attention, including its packing and softmax stages; previously the generic classifier left these in unknown/routing. These names account for another 1.017 seconds alongside 0.060 seconds of flash attention in this trace. Artifacts: `recovered-2048-profiled-16k-trace/`, `recovered-row-profile-analysis.json`. The background observer was suspended only during these two exclusive requests and resumed in `finally`; the server and prepared tiers remained intact.

At 352.10 TPS the runtime must fall by more than 29.6% to exceed 500 TPS on this same workload. The profile does not support pursuing launch gaps alone. The principal measured candidate remains compact expert projection execution, while a warm >50% FP4 roster must be measured before extrapolating this approximately 20% FP4 diagnostic to the target mixture.


### Small IQ2 gate/up selector candidate (not deployed)

The recovered-row trace motivates testing the existing cached selector decoder on the 64x64 small gate/up tile: that one kernel consumed 1.869 seconds in the sampled window. Source inspection confirms that this path already prefetches IQ2 packets, but still expands eight values with per-value conversions; the large qualified tile instead uses selector/sign tables and vector permutes. An isolated source copy in `small-selector-candidate/` applies the existing decoder to the small geometry only for D5120/H2304. Production source and the live process remain unchanged.

The candidate translation unit compiles. Device metadata reports 108 VGPR/40 SGPR versus canonical 114/36, identical 27648-byte LDS, no private memory or spills, and 16 WMMA instructions in either loop body. These are resource checks, not measured throughput. The existing CPU selector-table proof was rerun against the current ggml tables and passed; it does not prove device lowering or runtime equality.

A standalone HIP-module probe also compiles. It uses independent IQ2 gate/up payloads per expert, varied finite half scales across rows/K blocks, checks every BF16 output against the canonical kernel, and alternates timing order across four rounds. Its default geometry is 384 experts with 32 routed columns each; tail cases can pass smaller expert/column counts. It has not executed on the GPU: the warmed server retains the exclusive GPU session. Next planned exclusive kernel session must run output/tail checks before using the timing, then full mixed-FFN integration checks before any deployment. Neither a speedup nor satisfaction of the precision target is claimed.


## Idle recency starvation found during warm-up

The observer stopped after a five-minute native-count plateau at 281. Authoritative process inspection confirmed the observer was terminal while the server remained live. A bounded GDB stack capture showed the preparation worker waiting; ready/queued preparation counts were zero, no source/scratch pool loan was active, and baseline reclaimed bytes stayed at 11844403200. This was not treated as a reason to restart.

The original-pair preparation policy required both remaining baseline siblings to be absent from the last two journal windows. A broad prefill marks many experts with the same final journal sequence, which does not advance while idle. At sequence 73731, 11773 of 15360 experts shared that last-window value, leaving only 449 pairs eligible by the recency gate. A four-output-token diagnostic request advanced the journal to 73744 and increased recency-eligible pairs to 6156. Within the recorded follow-up interval, native versions grew 281→312 and baseline reclaimed bytes rose to 12819824640. The request also retires/rebuilds execution state, so this intervention alone does not isolate every ownership effect; the hard age veto is independently explicit in source. Artifacts: `warm-plateau-stacks.log`, `warm-plateau-recency.json`, `idle-recency-*-metrics.json`, `idle-recency-*-usage.json`. The tiny request is diagnostic, not a prefill qualification.

The source correction makes recency a ranking preference instead of an eligibility veto. It still finishes partially replaced original pairs first, then prefers old pairs and lower observed frequency. It only prepares unowned baseline IQ2 siblings; owned siblings remain untouched, non-baseline formats are excluded, the replacement is published before retiring the original, and existing pool/funding/graph-reader guards remain intact. This does not fully unload any expert.

The production selector now uses a small pure candidate/ranking policy with regression cases for a frozen all-recent roster, partial pairs with an owned hot sibling, non-baseline exclusion, stable ties, and unsigned recency boundaries. The server build passes; three focused CPU tests pass in 0.11 seconds. Deployment and live fixed-policy idle progression remain pending so the existing warmed process is preserved. After the diagnostic request, its observer was relaunched with the previous observations archived under `pre-recency-probe-*`. No completion claim follows from resident counts.

The isolated small-selector comparison also completed: all 263 common generated device function bodies retain identical normalized instruction sequences, with exactly one added small-selector kernel and no missing functions. Its static body has 2204 instructions versus canonical 2707, with the same 16 WMMA instructions. This is compile evidence only, not dynamically executed instruction counts or runtime speed.


## First clean prefill interval above 50% native FP4

On the unchanged e18446e4 server, background preparation reached 1100 native versions and triggered a fresh 16K coding prefill. The exact committed selection interval contains 2336647 expert selections, including 1249422 native selections. After subtracting the maximum 480 native selections attributable to the two output tokens, its conservative prefill FP4 share is **53.4502%**. Clean prefill throughput is **313.7009 TPS**, so the precision gate passes at 16K and the throughput gate fails. Both scheduler quanta used 2048 rows. This establishes no 64K/128K result and does not complete the goal. Artifact: `partial-bank-warm-16k/`.

The separate diagnostic request measured 315.75 TPS and at least 54.12% FP4; its instrumented throughput is not the clean headline. The attach window spans 10.030 seconds with 9.749 seconds of GPU kernel union (occupied wall, not a hardware-utilization or critical-path proof). It samples the early quantum of a 16K prompt, not 128K attention.

| Expert projection group in diagnostic window | Kernel time (s) |
|---|---:|
| Small IQ2 gate/up | 1.362 |
| Small Q2 down | 0.812 |
| Large native FP4 gate/up | 0.671 |
| Small IQ1 gate/up | 0.556 |
| Large native FP4 down | 0.396 |
| Large IQ2 gate/up | 0.396 |
| Large Q2 down | 0.324 |
| Small IQ1 down | 0.289 |
| Small native FP4 gate/up | 0.273 |
| All recognized expert projection kernels | 5.381 |

The table's final row includes additional projection kernels; it is not additive with its rows above. Total attention kernel time is 0.993 seconds. Source-name classification retains 2.782 seconds as unknown, including library GEMMs. Artifacts: `partial-bank-warm-profiled-16k-trace/`, `warm-profile-analysis.json`.

The 54 hardware samples in the clean client interval have median GPU clock 1572 MHz, package power 53.9895 W and GPU-busy indicator 98%; swap remains zero. Mean process CPU consumption is 3.74 cores. These cover tokenization and the journal tail as well as inference and do not establish per-kernel counters. Balanced chassis/power settings were not changed. Artifact: `warm-hardware-summary.json`.

Exceeding 500 TPS from this result requires more than a 37.3% reduction in request prefill time. Higher native coverage alone did not deliver that improvement. The next discriminating experiments are the prepared independent-payload small-kernel comparison and a larger-row FFN screen using representative routed-column distributions. More rows can amortize weight decoding across the long tail of compact experts, but the additional workspace must be funded without losing the required FP4 share. The new forecast/recency policies are built and CPU-tested but still undeployed; live integration and long-context qualification remain necessary.


## Exclusive FFN replay and batch scaling

After the clean warm measurement the server was stopped for exclusive model-free
GPU checks. No replacement production kernel was deployed. The real backend
workspace/forecast lifecycle fixture passed under GDB, including unfunded
forecasts, cancellation and keeping current inference runnable without invoking
its throwing expert loader.

The isolated small IQ2 selector candidate passes bit-exact BF16 comparisons,
tails, mixed-format exclusions, missing pointers and output canaries. Its
384-expert, 32-column gate/up test improves from 65.13 to 51.27 ms (1.27x).
However, full mixed FFN replay improves only about 3.3% at 2048 rows and 2.3%
at 4096 rows, with no improvement at 8192. This is insufficient as the main
strategy for the requested throughput and is not deployed.

The full FFN probe now accepts recorded per-expert selection marginals and
endpoint formats. It uses independent physical weight addresses, positive
weights on all six routes, and fixed weights/input and route prefixes across
batch sizes. It reproduces marginals, not actual token co-occurrence or hidden
states. The layer-15 synthetic mix is approximately 52.5% native FP4 by route;
that is not a new serving precision qualification. The fixture allocates all
three encodings separately; it is not a production single-copy residency test.

| Rows | Canonical FFN time (ms) | Rows/s | Relative rows/s |
|---|---:|---:|---:|
| 2048 | 126.239 | 16223 | 1.00 |
| 4096 | 170.110 | 24079 | 1.48 |
| 8192 | 276.827 | 29592 | 1.82 |

All three controlled runs pass the same-policy BF16 reference with zero NMSE
on their common first 16 rows. The previous compact GEMV reference quantizes
activations to Q8 and is not numerically identical to bulk BF16: an earlier
4096-row input failed its cross-policy screen in both unchanged and candidate
kernels. That diagnostic remains printed; the replay now explicitly compares
batch geometries under the production BF16 policy instead of loosening the
old tolerance. The independent canonical-versus-candidate checks remain needed
because the batch reference shares the production decoder.

Artifacts are `ffn-controlled-replay-*.log`,
`ffn-controlled-replay-receipts.json`, `ffn-bf16-replay-receipts.json`, and
`exclusive-kernel-receipts.json` under the qualification directory. All runs
completed with exit zero under the shared GPU lock and GDB. These are FFN
microbenchmarks, not network TPS; KV-only positions also skip some model FFN
work, so multiplying by every layer would be misleading.

The larger batch is the substantial measured opportunity. An 8192-row server
experiment still requires full 128K text/vision/draft workspace sizing and
physical admission, followed by actual serving throughput and committed FP4
selection measurement. Additional workspace can reduce native expert coverage;
the joint >500 TPS and >50% FP4 gate remains unmet.


### Optional 8192-row memory proof and deployment

Commit `6b31eee3` enables 8192-row topology only when the existing chunk setting
explicitly requests it. Startup fallback retains the largest proved kernel-pool
allowance, and forecast funding proceeds in bounded 16-GiB tranches; a partial
budget expansion does not publish executable geometry. Defaults are unchanged.
Four freshly rebuilt CPU suites pass (0.34 seconds), the full server/probe builds,
and the isolated implementation passed sanitizer and production syntax checks.

Full metadata-only target/draft/image sizing at 131072 history now succeeds:

| Rows | Execution floor (GB, decimal) | Kernel pool (GB) |
|---|---:|---:|
| 2048 | 16.112 | 0.542 |
| 4096 | 25.847 | 0.542 |
| 8192 | 46.588 | 0.705 |

These floors include the dormant 3.221-GB vision allowance and exclude fixed
bank owners. Text phase may omit that dormant allowance under the existing
explicit readmission policy. Neither the complete proof nor a logical budget
alone establishes physical fit alongside expert payloads. Artifacts:
`text-image-proof-131072-{4096,8192}-validated*`.

The rebuilt server was launched as PID1772004 using the temporary qualification
configuration `local-8192.toml` and the existing systemd profiling drop-in.
`config/local.toml` remains unchanged at 2048. The recency and forecast corrections
are now included in the launched binary. A bounded fresh 8K/16K diagnostic matrix
is scheduled after readiness; startup fallback and later funded geometry must
be checked in the journal. No larger-row serving speedup or >50% FP4 result is
yet established. No completion notification has been sent.


Startup selected the funded 1280-row fallback and retained a 674160640-byte
kernel pool from its short-history 8192-row proof. The separate 128K proof needs
705101824 bytes. Existing operating-profile guards correctly refuse a later
proof that exceeds the admitted pool; the row-only union is therefore
insufficient for long-context qualification. The follow-up must size a
conservative history-dependent kernel-pool envelope at startup/readmission,
without retaining full-context KV or prefill arenas. The current cold matrix
may exercise fallback only and must not be reported as an 8192-row result
without checking the actual journal quanta.


Commit `c7588e2f` fixes the history dimension for the opt-in wider batch. The
existing sizing producer enumerates intermediate attention threshold regimes;
its configured-history envelope retains only the scalar scratch allowance,
not full-history KV/arenas. A new `ds41-workspace-probe` trailing
`--startup-tiers` option exercises the exact startup-tier policy without model
weight loading. At configured context 460800 and warm history 8192 it passes:
all three tiers (8192/4096/1280) retain kernel pool **2290434048 bytes**, covering
the 128K requirement of 705101824. Warm execution floors are respectively
21481570304, 12883070976 and 9683472384 bytes. Artifact:
`8192-startup-tiers-full-history.jsonl` and its status/stderr. Full server and
probe build successfully. This correction is built but not yet deployed in
PID1772004; cold diagnostics still refer to the preceding `6b31eee3` binary.


The preceding cold matrix completed on `6b31eee3`: 8K **274.45 TPS / >=8.65%
FP4**, 16K **265.73 TPS / >=10.05% FP4**. All observed quanta stayed at1280
rows. Async8192-row proofs succeeded for those short histories, but no funded
row publication occurred. These are baseline fallback diagnostics, not evidence
of a larger-row speedup. After the matrix reached terminal state, the corrected
history-envelope binary was deployed and the service restarted as PID1773234.
A new bounded8K/16K controller is waiting for readiness. The global configuration
and power mode remain unchanged; temporary qualification config remains8192.
The original joint goal is unmet and no completion notification was sent.


### 2026-11-15 warmed precision gate and bounded library scan

The unchanged live process1788348 (production944b3044) completed another fresh
16K HTTP request after925 native experts had become resident. Measured prefill
was **334.7889 TPS** with a conservative **50.3215% FP4 selection lower bound**
(1,176,055 native selections /2,336,129 observed selections, subtracting the
maximum480 decode selections). Precision passes; throughput fails. This does
not qualify128K. Evidence: `state/qualification/prefill-fp4-20261115/`
`demand-kernel-warm925-16k/result.json`. The request still uses4096-row quanta;
the tested live-demand row-recovery change remains undeployed. Closing the
500 TPS gap from this sample requires1.494x throughput, before long-context cost.

A separate warmed diagnostic profile was captured and immediately snapshotted
to `warm925-profiled-16k-snapshot`, analyzed in `warm925-profile-analysis.json`.
The10.4295s trace contains8,528 kernels totaling10.1683s (97.50% union busy).
Dispatch-attributed GPU time: FFN4.6495s/45.73%, MUL_MAT2.6189s/25.76%,
attention1.8011s/17.71%, HC0.3147s/3.10%. These are sampled-window categories,
not a calibrated full-request or128K breakdown. Busy is not achieved compute
utilization; CPU synchronization time overlaps GPU execution. Launch-gap removal
alone cannot supply the required gain. The warmer mixture shifts the bottleneck
further toward FFN compared with the preceding colder profile.

The exact BF16-output hipBLASLt probe now enumerates all128 algorithms exposed
for each tested descriptor family, support-checks all128, finds55 supported
within64MiB, and locally brackets/refines the eight best coarse candidates.
All three scans completed: output_b6.343s, q_b5.387s, grouped output_a7.631s.
Best refined local speedups versus the existing default were respectively
0.761x,0.761x,0.777x: no faster candidate, hence no runtime replacement.
Raw samples and resumed-server receipts are `bf16-all-output-b`, `bf16-all-q-b`,
and `bf16-all-output-a` `.log`/`-receipt.json` files. Each isolated GPU probe ran
under GDB while the idle server was stopped, hardware drained, and the shared
GPU lease retained; the original process resumed afterward. This negative
result is limited to the installed library, exact layouts, workspace cap and
bounded candidate refinement; it does not rule out alternate kernels/layouts.

Next: use the warmed FFN breakdown, preserve best-ready residency, and deploy
the already-tested live-demand row recovery in a coordinated restart rather
than repeatedly losing the warmed tier state. Repeat paired fresh measurements
through128K after any change. The joint goal remains unmet; no completion
notification has been sent.


### Live-demand recovery deployed; next warmed verification pending

After both16K requests reached terminal state, the validated live-demand row
recovery binary was deployed and started as **PID1794316**. Deployment receipt
is `live-demand-recovery-deployment.json`; source SHA256
`4965a4a6c8814828ba7e3e3100afe7a14afd04f464ef863ec966b66790ce9789`.
The previous executable is retained as
`build/server/ds41-server.before-live-demand-recovery`. No kernel or numerical
precision change accompanies this restart. A PID-identity-checked controller
`run-live-demand-recovery-seed.py` waits for readiness and then runs one fresh16K
seed. Startup and warming are not qualifying throughput results.

Amdahl screening with the warmed sampled GPU shares puts a2x FFN-only change at
roughly434 TPS from334.79. FFN alone would need approximately3.61x to reach500;
these are screening estimates, not measured end-to-end predictions. Therefore
larger effective batch size and savings in linear/attention work remain relevant.
The recorded compact-FFN8192-row replay improvement cannot be applied as a
blanket full-model speedup, especially to the now warmer FP4 mix.


### Production row recovery verified on successive fresh requests

PID1794316 cold16K completed **430.3538 TPS / >=2.0503% FP4**. Its subsequent
decode selected32K-history/4096-row geometry. The second fresh16K then published
16K-history/**8192-row** geometry in the same14,142,148,608-byte bank, with both
bulk quanta using8192 rows. This is direct production evidence that historical
decode workspace does not permanently restrict the next shorter prefill.
The repeat measured **398.7296 TPS / >=12.1210% FP4**. These cold adaptation
requests do not establish a throughput improvement at matching expert residency.
Evidence directories: `live-demand-recovery-cold-16k` and
`live-demand-recovery-repeat-16k`; journal records21:01:35 growth and the two
21:01:35/21:01:54 bulk quanta. The final decode can again choose4096 rows; that
is appropriate for its actual history, and later bulk work must readmit.

The new warm-gate controller observes the original PID and memory every15s,
then runs one fresh paired16K request after925 native versions are resident.
The count is only a trigger; success still requires measured expert selection
precision and throughput, and eventual128K verification.

The remaining unused-slot reservation audit is in
[deferred-slot-workspace-audit.md](deferred-slot-workspace-audit.md). Directly
identified three-slot logical savings total215,150,592 bytes, while large
prefill arenas are serialized/shared. Physically lazy buffers and admission
budgets are distinguished. No unsupported verifier/platform credit was taken.


### Hardware counters enabled for fast isolated FFN investigations

The installed SDK actually returns nonzero gfx1151 per-dispatch counters.
`current-counter-availability.log` records supported names; WaveDepWait and
WaveIssueWait are not supported on this architecture. An isolated attention
smoke test collected SQ_INSTS_VALU/LDS, followed by real FFN fixtures at
5120 embedding /2304 intermediate, eight experts and64/128 input rows.
The server was idle, group-stopped and hardware-drained while retaining its
GPU lease, then resumed as the same PID. Each FFN counter fixture took about
2.23s including GDB and correctness tests, preserving warmed server residency.
Artifacts: `ffn-counter-{small,large}-trace`, `ffn-cache-small-trace`,
`ffn-occupancy-small-trace`, and their receipts/logs.

At64 rows, all-native versus all-compact scenarios use identical routes with
48 columns per expert. Native small gate/up records73,435,392 VALU instructions,
versus74,401,920 for IQ2. Their active-CU occupancy metric is approximately
31.7 versus31.4 waves; these are waves, not percent. Counter-instrumented
times are about2.7 versus1.7ms. FETCH_SIZE reaches roughly285,644KiB native
versus69,237KiB IQ2. These are separate counter passes with aliased random
expert payloads, not a production DDR-traffic census or unprofiled speedup.
The metric is based on GL2C external read requests; do not equate its totals
with independently calibrated physical DDR-controller bytes. Nevertheless the
matched-occupancy fixture disproves an assumption that native FP4 must always
be cheaper per route merely because its share of time is smaller in a hot
server trace. Native and compact both use BF16 WMMA after weight decoding.

The bounded serial histogram diagnostic is integrated in75ffc160 and the full
server/CPU-fixture build passed. It is default-off and not deployed in the
live server. It captures at most one quantum's bounds and formats with the
version lease retained, validating scratch lifetimes, without graph output
marks or activation/weight dumps. Real GPU readback qualification remains
required. It enables choosing padding/layout/decoding work using actual
per-format expert occupancy rather than whole-request averages.


### Fresh64K adaptation diagnostic and late-context profile

The live-demand recovery process completed a fresh65,536-token request at
**261.0057 TPS / >=29.5039% FP4**. This is an instrumented adaptation diagnostic,
not clean qualification: a10-second profiler attach overlapped late prefill.
The request incurred owner-release/funding waits before its first bulk quantum
and at subsequent history growth. Most later quanta used4096-row admitted
geometry, preserving the resident baseline; no swap/missing-expert/demand-disk
wait was observed in the checked metrics. Initial8192 rows do not imply8192
rows could be funded at every later context. The final decode grew the admitted
history to131072, but that is not a128K input benchmark.

Artifacts: `live-demand-recovery-cold-64k/{result.json,benchmark.json}`,
`live-demand-recovery-cold-64k-status.json` (explicitly non-clean), and
`live-demand-late64k-{snapshot,analysis.json,status.json}`. Raw harness result
flags remain preserved; the companion status records profiling contamination.
The warmed native observer was paused while the request owned the measurement
interval, then resumed in the controller's cleanup path.

The late10.2612s trace contains9.4505s GPU union (92.10% busy):
FFN4.321s/45.7%, MUL_MAT2.128s/22.5%, attention1.698s/18.0%,
indexer scoring0.418s/4.4%, HC0.259s/2.7%. These are partial-window categories,
with mixed graph shapes, not a calibrated per-token or pure4096-row census.
They reinforce FFN priority without claiming every non-GPU interval is removable.

ISA review found a concrete native FP4 issue consistent with the matched
fixture's excess fetches: dynamic indexing of its eight-entry `constexpr`
magnitude table emits global constant-memory loads rather than a register
lookup. A separate candidate will replace the table with exact bit/register
construction and retain scale multiplication, sign handling and BF16 rounding.
Exhaustive decoder validation and matched counter/timing tests are required
before deployment; no speedup is yet claimed for that candidate.


### First register-decoder candidate rejected by same-process tests

The first native FP4 candidate removes every eight-entry magnitude-LUT global
reference but constructs binary32 magnitudes arithmetically and retains scale
multiply plus BF16 rounding. CPU and GPU exhaustive16codes×256exponents
passed bitwise at the BF16 boundary, including signed zero and exponent255.
ISA has no new scratch or occupancy loss; projector registers rise by two.
However native small GU VALU instructions increase73.44M→101.45M and measured
FETCH_SIZE decreases only modestly in the aliased-payload fixture.

Separate-process whole-FFN ABBA appeared5–6% faster, but its untouched compact
control also improved. That is not credible candidate speedup evidence. A
stronger probe loads both exact production codeobjects into one HIP process,
warms each arm500ms, alternates eight32-repeat event batches on identical
buffers, and checks the complete GU/down output bytes. Results:

| Fixture | Stage | Baseline ms | Candidate ms | Speedup |
|---|---|---:|---:|---:|
|48 columns/expert|Gate/up|1.713684|1.693588|1.012x|
|48 columns/expert|Down|0.826002|0.847948|0.974x|
|96 columns/expert|Gate/up|2.357295|2.424401|0.972x|
|96 columns/expert|Down|1.275495|1.301254|0.980x|

Reject this candidate for production; removing loads alone did not improve the
measured bottleneck. Artifacts `native-register-inprocess-{small,large}` logs
and receipts, `native-register-inprocess-analysis.json`, and
`native-register-counter-small-trace`. Source/compiled artifacts remain in the
separate experiment worktree/candidate directory, not the running binary.
One follow-up will compose BF16 directly for the exact normal dyadic cases,
retaining arithmetic fallback on subnormal/overflow/NaN boundaries. It must
pass the same exhaustive and same-process gates; no gain is assumed.

The exact-count occupancy replay harness b320b049 is built and CPU-tested.
It preserves captured format/marginal counts and six distinct experts per
token using deterministic Havel–Hakimi allocation, with validation before
backend creation. It intentionally does not reproduce original co-occurrence,
activation distribution or model quality.


### Direct-BF16 candidate also rejected; histogram GPU qualification passes

The second native decoder composes BF16 directly for normal scale exponents
2..252 and retains the original multiply/rounding at boundary exponents.
Exhaustive4096 CPU/GPU cases and complete kernel outputs are bitwise equal.
The same-process warmed production-codeobject probe nevertheless measures:

|Fixture|Stage|Baseline ms|Direct BF16 ms|Speedup|
|---|---|---:|---:|---:|
|48 columns/expert|Gate/up|1.770632|1.918017|0.923x|
|48 columns/expert|Down|0.902108|0.959117|0.941x|
|96 columns/expert|Gate/up|2.486957|2.777852|0.895x|
|96 columns/expert|Down|1.321651|1.408606|0.938x|

Reject this candidate too and stop decoder variants. Source/ISA simplification
is not evidence of faster execution. Negative source references remain on the
separate experiment branch: e8a70112 and0263901e; neither was integrated into
production. Timings are in `native-direct-bf16-analysis.json`; raw logs and
receipts are `native-direct-bf16-inprocess-small` and
`native-direct-bf16-inprocess-large-retry`. The first large attempt failed the
hardware-drain prerequisite, launched no GPU probe, and resumed the original
server. The unique retry completed successfully.

The actual serial histogram GPU hook now passes the mixed1/4/16 fixture through
all40 layer files, with a real HIP payload lease, exact captured counts/formats,
and unchanged graph marks/pointers. Root GDB receipt:
`serial-bulk-histogram-gpu-receipt.json` (exit0,11.20s); log records
`serial_histogram_hook=PASS layers=40`. The fixture also exercises the exact
replay parser. Code4e81d818 registers this regression; no model/kernel behavior
changed. The hook is still default-off and absent from the live executable,
so real-model capture requires the next coordinated deployment.

The differing late-layer graph sizes/counts are expected from the existing
exact causal dependency cone (`deepseek4_prefill_plan.h:14` and stager
initialization): later non-source decoder layers need only a shrinking suffix.
Do not compare every layer against prompt_tokens×six routes or charge all40
layers full-prefix work. Per-layer capture tokens must be used for roofline
and padding calculations. Zero-weight routes are also excluded from the
committed precision journal.


### Concrete interval admission: metadata and executor validation

The first clean 128K run remains **307.9207 TPS** with a conservative
**50.8273% native FP4 routed share**. It passes precision and fails throughput;
no faster real-model result is established by the following tests.

Six real-model metadata probes covered early, middle and late 8192-row
intervals, with verifier history ceilings of 131072 and 262144. Complete
execution floors were respectively 7,782,928,384, 8,231,010,304 and
11,124,248,576 bytes, unchanged by those verifier ceilings because fenced
phases reuse storage. Including the 556,638,208-byte fixed owner component,
they fit the existing 14,458,359,808-byte bank. These are allocation proofs,
not physical bandwidth or throughput measurements. Evidence:
`exact-interval-metadata-six-cases{,-receipt}.json` and matching log under
`state/qualification/prefill-fp4-20261115/`.

The small GPU executor regression initially exposed a genuine descriptor
mismatch: the sizing graph created a standalone expert journal while the
producer uses a per-layer view into a shared transport root. Commit e00293f2
uses the producer's layout helper, preserving root geometry and layer offsets;
it does not relax topology matching. The corrected regression passes under
GDB in 2.49 seconds, including rejection of malformed endpoints and corrupted
proofs, scoped 64-row execution above a 32-row global ceiling, and exact
KV/compressor checkpoint and continuation comparisons. The three focused
CPU tests and concrete owner-sizing fixture also pass. Evidence:
`exact-interval-journal-view-fix{,-receipt}` and `journal-view-owner-cpu.log`.

The candidate has been selected for a real-model deployment with a preserved
previous binary. Startup, fresh-prefill throughput and routed precision still
need verification. No completion claim follows from synthetic tests.


Read-only follow-up review identifies a planning risk to check in the real
candidate run: verifier cache keys follow `execution_history`, which can grow
between scheduler quanta. A new key costs seconds, whereas the 40-layer
interval descriptor pass itself is cheap once cached. Slot admission already
funds the full known prompt's physical paged capacity, so per-quantum physical
block churn is not established for one 128K request. If real logs confirm
repeated expensive misses, use one request-owned verifier history covering
the known prompt and current admitted peer ceiling; keep the scoped cache
bound at `end+1`, with no change to broad execution authority or kernel-pool
checks. This is a proposed remedy, not an implemented optimization.


### First deployed interval smoke: dynamic page-map proof rejected

The fresh 16K candidate smoke completed at **314.0809 TPS**, with only
**2.1081%** conservative native FP4 routing while cold. Neither gate passes.
More importantly, both exact interval proofs failed with `verifier sizing
rows rejected` (5.35 and 5.24 seconds), so this is not a measurement of the
new scoped admission path. Existing broad admission safely handled the
request. The allocator/executor test remains valid but did not cover this
real-model descriptor geometry.

The verifier sizing loop constructs synthetic tables with a configured
per-slot physical offset. With lazy physical pool allocation, later slots'
IDs exceed the actual physical block count, even for geometry-only planning.
The earlier metadata probe allocated descriptors for the full configured
pool and therefore missed this condition. A regression and corrected
synthetic map are in progress. The diagnostic now accepts
`--physical-blocks=N` to exercise the actual partial-pool geometry explicitly.
Artifacts: `exact-interval-cold16k/`, `exact-interval-smoke-status.json`;
live candidate PID1810307, deployment hash in `exact-interval-deployment.json`.


Partial-pool proof fix 70620a72 now passes the failing real-model probe with
256 physical blocks (13.14 seconds, GDB exit0), and all six exact 8192-row
interval cases with 1026 physical blocks (33.06 seconds, exit0). Maximum
execution floor remains 11,124,248,576 bytes; the 556,638,208-byte fixed owner
component fits alongside it in the existing bank. The sizing-only page map
may alias physical IDs to represent independent maximal shapes; it never
becomes an executable map or permits concurrent sequences to exceed actual
capacity. Counts, raw addressing, indexer tile shape and bucket padding are
checked against the full-pool reference; the old mapping fails the regression.
Four focused CPU tests pass in 0.16 seconds.

Evidence: `partial-pool-verifier-{before,after}` logs/receipts and
`partial-pool-exact-six-after` log/receipt. Corrected candidate deployment is
recorded in `partial-pool-deployment.json`; readiness and the next fresh16K
smoke are tracked by `run-partial-pool-smoke.py` and its status file. The first
candidate's cold314TPS result is retained, not overwritten. Throughput and
precision at128K remain unqualified for this corrected candidate.


### Expected limit of larger batches and next profiling target

Existing controlled complete-FFN replay measures 1.229x per-token throughput
for 4096→8192 rows; the independent BF16 replay gives 1.253x. These are
component measurements, not new server results. Even applying 1.253x to the
entire clean307.92TPS baseline would give only386TPS. The batch change is
therefore insufficient evidence of a path to500TPS by itself.

The retained late64K trace contains2.144s in SMALL compact IQ2 gate/up plus
Q2 down,52.0% of4.120s routed-projection time and20.9% of10.261s captured wall
time. Current SMALL code decodes full weight tiles even when only a small
number of routed columns is active; the active-column check skips WMMA
fragments, rather than the weight codec. In the existing synthetic4096-row
replay,223 SMALL IQ2 experts average23.64 routes and issued16-row fragments
exceed useful rows by34.8%. Combining equal work into8192 rows reduces IQ2
weight-tile decodes564→340. Those are synthetic weighted marginals, not a
captured live route histogram or measured physical DDR traffic.

The next profiling question is whether raw/codebook delivery, LDS transport,
or WMMA dependencies dominate this SMALL population. An independent-payload
replay is needed; alias-heavy microbench counters cannot answer it. The
previous SMALL-selector, native register-LUT and direct-BF16 candidates remain
rejected. No new kernel candidate has been selected from this analysis.


### Production topology parity and independent SMALL instruction trace

The corrected partial-pool candidate's fresh16K request now obtains a complete
interval proof (7.04s, floor7,789,203,456B), but is rejected before allocation
by the topology guard. Thus it supplies no throughput result. Its128K followup
controller was stopped. A second short diagnostic reproduced the same failure
and captured150 topology descriptions without another model reload. The
bounded temporary debug environment edit was restored afterwards.

The dump identifies a real producer/descriptor mismatch: the physical loader
uses qualified F32 static norm mirrors, while metadata descriptors retain BF16
norms plus cast operations. Runtime external-owner enumeration also omits the
mirror context. A shared-predicate descriptor/binding correction and focused
regression are in progress; do not bypass the topology guard. Evidence:
`partial-pool-cold16k/`, `live-topology-diagnostic/`,
`enable-live-topology-dump.log`, `restore-live-topology-dump.log`; captured
facts currently reside at `/tmp/ds41-topology-1812017/`.

A projection-only SMALL IQ2 gate/up harness uses the unchanged current device
ELF and full36x769 launch grid with223 independently generated expert payloads
and5271 valid routed columns. It allocates1,738,304,392 explicit device bytes,
without loading unused native/down weights. GPU correctness passes in2.34s:
12,144,384 active BF16 words checked against the F32-store path plus64 CPU FP64
spots (NMSE1.18e-6, max absolute0.000512). These are synthetic finite legal IQ2
weights, not model-quality or complete-FFN throughput evidence.

A full-grid CU1/SIMD0 instruction trace then completed under GDB in30.73s,
including27.25s CPU output generation; server1812017 was resumed afterwards.
The capture is being checked for overflow/completeness and dependency stalls.
No optimization claim is made from profiler exit status alone. Artifacts:
`small-projection-{correctness,att}` logs/receipts and
`small-iq2-att-projection/{plan.json,capture/}`; source6d667658.


Capture integrity follow-up: the ATT decoder explicitly warns that the trace
was cut off before all waves ended. The normal process exit and numerical
oracle do not establish complete profiling coverage. Analyze only verified
complete waves with their expert/column selection bias stated; do not report
an unconditional whole-kernel wait census or choose a kernel change from the
truncated tail. No retry has been run at this point.


Norm parity fix93ef6021 uses the physical loader's existing norm predicate and
binding helper to create payload-free F32 mirror descriptors, and includes
the physical mirror context among external owners. The descriptor regression
fails against the old loader and passes against the candidate. Candidate
server/probe/descriptor targets build successfully.

Validation policy correction: standalone probes previously inherited only
`EXECUTOR_DEFAULTS`; the serving launcher also sets norm-mirror, paged-map,
MTP and other policy flags. Those older probe figures are diagnostic geometry
evidence, not exact live-policy parity. Fresh HTTP performance results remain
unchanged. `run-live-policy-metadata.py` now copies the live process's LUCE/GGML
settings into the isolated metadata probe. Six live-policy interval cases pass
in51.08s, GDB exit0, with execution floors7,789,203,456 /8,237,285,376 /
11,130,523,648B for early/middle/late intervals at both verifier ceilings.
Including the556,638,208B fixed owner component still fits the bank. The prior
40s attempt was explicitly terminated by cleanup during the larger verifier
proof and the server resumed; the bounded longer retry is separate evidence.
Artifacts: `static-norm-live-policy-exact-six-retry{,-receipt}` log/JSON and
`static-norm-live-policy-graphs/`. Graph parity review is pending before any
new deployment. The150 captured live graphs have also been persisted in
`live-topology-diagnostic/graphs/`.
