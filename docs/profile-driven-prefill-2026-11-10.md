# Profile-driven four-stream prefill work

Performance work resumed on 10 November. The target is **1000 aggregate fresh
prefill tokens/s for four independent 131072-token streams**: 524288 tokens in
at most 524.288 seconds, measured from first request start to last first token.
The last qualified untraced result was 569.632 TPS, not 400 TPS. No new gain is
claimed yet.

The serving service and its two-slot image configuration stay separate from this
experiment. The benchmark uses four slots, 401408 context capacity, 2048-row
member chunks, text-only AR, the existing exact indexer and unchanged adaptive
expert policy, activation precision and balanced power mode. Capacity is not the
benchmark prompt length. The user service remains stopped during GPU tests.

## Measurement first

A fresh current-build trace completed at
`~/ds41-benchmarks/prefill1000/profile-driven-20261110-v1/`. It freezes the current
server and GGML libraries, reuses the previously qualified concurrent-request
barrier, identical diverse prompts and the HIP/kernel/ROCTX correlation protocol.
It collects clock, power, pressure and expert-residency history. The launcher
holds the shared GPU lock, has finite startup/request/process deadlines, and
records terminal state before analysis. This is an instrumented attribution run,
not an untraced performance result. No runtime optimization was added before it.

We will attribute CPU/dispatch gaps separately from kernel intervals, then use
small current-kernel fixtures to investigate exposed instruction or delivery
frontiers. Overlapping wave stalls are not summed into device idle time. Logical
bytes, GCEA request bytes and physical DDR traffic remain separate quantities.

The first question is whether the old critical path still applies: approximately
34% expert matrices, 26% dense matrices, 11% attention/packing and 5% outside
recorded kernels. If it does, launch elimination alone cannot close the gap.

## Decisions already supported by earlier profiles

- Advertised 50 TF/s is not a sustained engine measurement. Existing varied-operand
  raw BF16 WMMA reached about 38 TF/s in the retained power mode; ordinary GEMMs
  reached about 20–24 TF/s. There is room between practical kernels and raw issue,
  but it cannot all be assigned to memory stalls.
- Useful dots at 1000 TPS require about 18.43 TF/s, before codecs, normalization,
  activation, top-k, padding, copies, I/O and dispatch. A 25-TF/s matrix engine
  leaves little room for those costs. Both arithmetic delivery and non-dot work
  need improvement; no single current family supplies the whole reduction.
- Separate-stream overlap of Q_B with expert GU and attention was measured before.
  It produced real overlap but little complete-operation gain because participating
  kernels slowed. Overlap is not a free bandwidth or compute multiplier.
- Current compact-GU local barriers, scale packing, wider tiles, raw load address
  spaces and prefetch variants already have negative complete-cost results.
  Native raw FP4 prefetch is already integrated. These will not be repeated under
  new names.
- Current Q2 down-projection ATT already exposes scale-byte completion and LDS
  handoff dependencies. Another capture of the same filtered kernel is not useful
  unless the fresh profile reveals a distinct route/context-dependent question.
- A native-GU rocBLAS complete-cost control remains unfinished. It is a legitimate
  library comparison, but even a 2x isolated gain would save only about 3% of the
  earlier profile wall. It cannot serve as the main 1000-TPS strategy.

## Gate for the next implementation

For each proposed change, record the measured dependency or wasted work, the
source/ISA path, its fraction of the current critical path, and a small decisive
test. Architectural changes must account for extra workspace and operand traffic,
publication/cancellation ownership, precision boundaries and total completion
cost. A promising isolated kernel must then pass numerical and ownership checks
and improve the actual four-stream workload before changing the headline TPS.

The aim is a material reduction in the critical path, not a tile sweep justified
only by a theoretical peak or a long list of individually small gains.

## New bounded discriminators prepared during the trace

The preserved Gufo container contains a coherent ROCm 7.14 math/runtime stack,
whereas the engine's ordinary math calls use system 7.2.4. The previous vendor
screen did not test this library population. A [matched version comparison](design/rocm714-vendor-comparison.md)
uses identical frozen synthetic BF16 fixtures for Q_B, output-B, output-A and
shared GU, separate process arms and actual dependency-map checks. It charges
identical conversions and applies predeclared numerical gates. No installation,
service update or inference precision change is made. AMD's
[gfx1151 tuning change](https://github.com/ROCm/rocm-libraries/pull/7468) is source
motivation, not a result on our hardware.

A separate sizing discriminator checks task-specific 131200-token capacity
(131072 prompt plus output room), rather than the legacy 401408 capacity. Exact
fixed-plane source arithmetic saves 3.221 GiB. Production currently gates the
packed coordinator on the old capacity and 2048-row maximum; changing a TOML
value alone would lose that path. A private diagnostic checks current
4096-row metadata families and fallback sizing. This is not runtime admission
or evidence that larger batches will be faster. Existing larger-N negatives
remain applicable and any candidate must beat the current complete FFN.

Repeated current GU/down ATT, local fences, raw-load address spaces and wave64
were rejected as next experiments after checking their existing receipts: the
questions were already answered. Installed counters also lack a qualified
ready-wave predicate. We will not mislabel aggregate wave-wait counters as
GPU-global idle or invent a ready-wave utilization number.

## Completed current-build trace

The [fresh profile receipt](evidence/current-four128k-20261110/README.md) records
502.444 instrumented TPS, 663893 uniquely correlated kernels, and the current
component table. Matrix work remains dominant; outside-kernel time is 4.96%.
No new untraced performance improvement is claimed.

## Follow-up results and next gates

The [ROCm 7.14 all-algorithm receipt](evidence/rocm714-all-bf16/README.md)
closes the default-library selection question for three major tested shapes.
All 676 returned algorithms were examined per shape, followed by numerical
checks and warm winner-only timing. Output-B improves from 20.719 to
24.062 TF/s; Q_B and shared GU show no substantial improvement. This is not a
30-TF/s solution and no production stack/dispatch change has been made.

The task-specific 131200-capacity diagnostic completed all 16403 current
4096-row sizing graphs. Its execution floor is 15794520064 B and fixed planes
1776361472 B: mandatory total 17570881536 B, about 949 MB less than the old
401408-capacity/2048-row profile. This is private metadata sizing with narrowly
checked scratch accounting, not production admission. A matched current-library
control now compares two adjacent 8192/8188-token routed populations with a
joined 16380-token population. It must improve complete routed-operator cost,
including pack/scatter, before larger batches justify a coordinator change.

A source review of an external WMMA implementation found genuinely different
chunked operand-prefetch and LDS replenishment scheduling. Its published
FP16-output/accumulation results are not our precision. Only its BF16-input,
F32-accumulation path can be considered, charging the engine's canonical BF16
result boundary and any layout/transport costs. Source/resource qualification
precedes a bounded actual-shape comparison; no speed is claimed from its README.

An optional [read-only UMC capability check](design/umc-readonly-capability-probe.md)
is prepared. The user has been asked to run it as root because the CPU reports
zero UMC counters through CPUID and Linux does not expose that PMU. It reads four
documented MSRs only: no programming, reserved-bit access or power-policy change.
Readable registers would still require a separate saved/restored calibrated
counting experiment before reporting physical DDR bytes.

The [adjacent-histogram larger-cohort test](evidence/adjacent-hist-ffn/README.md)
completed with full-output bitwise checks, replay/guard and payload-immutability
checks passing. Across four observed format populations, larger-cohort routed
operator gains were only 2–9%; neither primary population met the predeclared
10% gate in both rounds. Halving captured nodes did not halve runtime. Production
cohort admission remains unchanged; the sizing result alone is not justification
to widen it.

The user ran the read-only UMC probe successfully: all four documented endpoint
MSRs were readable and zero. This does not prove counting support. A bounded
response test using only documented control registers is being prepared for
review; no counter programming or reserved HWCR access has occurred.

The external WMMA control also completed: its FP32-accumulation raw GEMM is
only 1.7% faster than best Lt, and charging the canonical result transport makes
it 1.49% slower. It fails the complete-cost gate; no Q_B compilation or tile
sweep follows. The [same-trace dense-role census](evidence/current-four128k-20261110/README.md#dense-roles-in-this-same-trace)
also limits output-B itself to 4.94% of instrumented wall. We will not mistake
an isolated 16% GEMM gain for a 16% engine gain.

## Calibrated physical DDR result

The [completed UMC measurement](evidence/umc-calibrated-profile-v1/README.md)
passed known-byte calibration, every child correctness check and verified
counter restoration. Streaming reads reached 239–241 GB/s; streaming writes
about 224–225 GB/s in the unchanged power mode. Replayed FFN BIG kernels used
only 11–26 GB/s, Q_B GEMM about 41–42 GB/s and output-B GEMM about 27 GB/s.
Real pinned noncoherent expert payloads behaved similarly to ordinary GPU
payload allocations. No large backing-allocation penalty was exposed.

This closes aggregate DDR saturation as the explanation for these warm fixture
delays. It does not exclude cache delivery or memory latency, and does not
measure changing-layer whole-server traffic. Existing packet assembly,
lookup and LDS dependency traces remain the relevant source of the next
instruction/data-delivery hypothesis. No new serving TPS improvement or
production optimization is claimed from this measurement.

## Cooperative decoder compile experiment

The [cooperative magnitude producer](design/cooperative-iq2-magnitude-producer.md)
was checked with independent source/ownership review and small isolated
compilations, not model startups. It removes fourfold repeated magnitude
construction by assigning unique groups to all lanes and using existing
LDS padding/barriers. Compiler inspection found and corrected indexed-array
materialization; the final register-only selector still spills six VGPRs
and uses 28 private bytes. A subsequent CFG audit narrowed this to three
reload sites within the K64 loop, so the earlier conservative scratch cutoff
was superseded by one predeclared bounded timing run. The unchanged candidate
passed full bit-exact/FP64/immutability checks but lost both complete-GU
controls: 2.277→2.406 ms at q128 and 5.921→6.327 ms at q341. It was not integrated. The [complete evidence](evidence/iq2-cooperative-magnitudes/README.md)
records every compile, actual ISA, resources and full-loop instruction counts.
No serving gain is claimed. This closes this implementation, not every
possible cooperative decoder architecture.

The [fresh attention/indexer audit](evidence/current-attention-indexer-architecture-audit.md)
also reconciles the current fused consumer with older negative experiments.
It does not identify a new evidence-backed large candidate; earlier global
score/probability fusion and typed projection edges must not be proposed
again as if untested.

## Measured request-locality gain in compiler-generated Q_B

The retained IREE ATT shows long packet-readiness waits despite substantial
prefetch lead. Its exact generated grid walks all 256 weight tiles before
reusing one for another query tile. A [tile-address proof](evidence/iree-qb-raster-hypothesis/README.md)
motivated one token-fast remap. The installed transpose flag is a verified
no-op on this flattened kernel; a controlled late-IR experiment instead
compiled baseline and remap with the same available LLVM 23 backend.

The [completed comparison](evidence/iree-qb-late-raster/README.md) changes only
two scalar shift instructions; all remaining instructions, resources and
descriptors are identical. It passes direct bit-exact comparison of all
67,108,864 BF16 outputs, plus the inherited CPU/FP64/guard/immutability checks.
Kernel duration improves from 10.160 to 7.696 ms, 1.320x. This is a real
request-locality effect, but does not isolate its cache or memory-service
level. The same-run rocBLAS reference remains faster at 7.063 ms. No engine
integration or new serving TPS is claimed.

The [paired instruction traces](evidence/iree-qb-raster-independent.md) now
close on 206 baseline and 205 mapped complete waves. Median K32-frontier
duration falls from 6307 to 1588 raw ticks. The first packet-readiness gate's
mean extra wait falls from 3146 to 727 ticks despite shorter load-to-gate lead
(4561 to 4066 ticks). Per-wave matrix-issue cadence does not improve. This
supports improved operand readiness from locality, rather than a faster
arithmetic instruction sequence. The remaining delays mix packet tails, LDS
publication and operand delivery; they are not all removable idle time.

The next [whole-operator compile gate](evidence/mxfp8-whole-operator-source-gate/README.md)
tests compressed MXFP8 tile decoding directly into the matmul's on-chip operand
path and canonical BF16-round-to-F32 output stores. It targets intermediate
traffic and launches, retaining the existing BF16 input conversion and numerical
boundaries. The first gate is compiler feasibility and actual resource usage,
not a GPU tuning sweep. No production change or speedup is claimed yet.

The initial compiler checks expose two specific obstacles: default dispatch
formation separates decoding from GEMM; an explicit single dispatch then fails
to tile the blocked producer. Removing its reshape identifies an unsupported
semi-affine packed-addressing map. These are compile-only findings, retained in
the [dispatch/tiling receipts](evidence/mxfp8-whole-operator-explicit-dispatch/README.md),
not GPU performance failures or proof that fused decoding is impossible.

The [captured-extract repair](evidence/mxfp8-whole-operator-extract/README.md)
subsequently compiled one on-chip-decoding kernel and passed all 67 million
output/FP64/ownership checks, but lost complete-operation timing: 12.187 ms
versus 9.431 ms. Its qualified instruction trace exposes many scalar byte loads.
A [proven packed-word lowering](evidence/mxfp8-whole-operator-words/README.md)
reduces static global loads from 108 to 24 without changing encoding or numerical
boundaries. It passes the same checks, but still loses its matched complete
control: 10.826 versus 9.402 ms. Neither kernel is integrated. This closes this
particular whole-operator implementation; reduced logical traffic or fewer
loads alone do not establish a faster matrix/codec schedule.

## Expert-stage residency discriminator and baseline reconciliation

The [register-only mixed-arithmetic control](evidence/mixed-wmma-issue-control/README.md)
completed without a model load: its fixed packet adds 24.0% kernel time at
unchanged matrix operands/resources. It does not reproduce current production
dependencies or establish a mixed-instruction roof.

A [paired K32 one-bank expert kernel](evidence/compact-gu-k32-paired/README.md)
then tested a specific resource mechanism: reduce shared staging from 55,296 to
30,720 bytes while retaining fused G/U and the same K16 arithmetic. It compiles
without spills, and the module API predicts two active blocks versus one.
Both small numerical cases pass in about three seconds total. Complete timed
GU nevertheless regresses: 2.231→2.441 ms at q128 and 6.119→6.876 ms at q341.
Its validated trace has more overlapping sampled waves but doubled staging
barriers and more scalar/control work. It is not integrated or retuned.

The trace audit also corrects a stale instruction baseline: current c382
cached-selector GU has about **5.30 non-matrix vector entries per WMMA** over
the full function (4.75 in its matrix core). The old 12.59 figure describes the
pre-selector canonical implementation. Neither that old count nor the synthetic
8.375-packet control is a calibrated current-engine roof. Further decisions must
use the current code-object census rather than counting already-removed work.

## Whole-system scale of the remaining gap

The [coupled critical-path budget](design/four128k-coupled-critical-path-budget.md)
requires a 43.04% reduction from the qualified untraced baseline. In the traced
attribution, dense matrices plus all conversions occupy 30.62%, expert matrices
34.24%, and the remainder 35.14%. Optimizing only the first bucket cannot close
the target, even if it vanished. If those weights transfer to the untraced run,
doubling both matrix/conversion buckets would yield only about 843 TPS with the
remainder unchanged. This is a conditional budget, not a prediction. It explains
why a valid isolated fusion must be paired with substantial expert and other
critical-path gains before claiming a route to 1000 TPS.


The subsequent [collective-state sweep](evidence/compact-gu-k32-paired/README.md#collective-wave-state-timeline-audit)
closes every retained wave timeline. In the sampled SIMD, at least one wave is
in EXEC for 85.82% of the current capture and 85.22% of the paired-K32 capture.
More observed overlap did not reduce the sampled no-EXEC fraction. These are
not global GPU utilization counters or matched latency samples. Occupancy
records lack valid extended workgroup IDs, so physical block residency remains
unproven. This further closes occupancy-only K-stage changes; it does not
establish a global memory-stall roof or change the 569.632-TPS server baseline.

## A producer bottleneck whose decoder has since changed

The earlier common-barrier producer/consumer trace showed consumers waiting for
weight delivery, but its producer retained the older eight-magnitude decoder.
A [current-selector control](evidence/current-selector-specialized/README.md)
now compiles the same fixed role/staging organization with three-magnitude
selectors and also puts the current cached selector in the matched raw-G/U
baseline. The candidate passes compile-only resource and initial packet-order
checks (232 logical VGPRs, zero spills/private bytes, 61,440 bytes LDS). This
reopens one precisely changed dependency balance; it does not invalidate the
old measured regression or justify a role/tile sweep. GPU correctness and
complete raw-operation performance remain untested, and no serving change is
integrated. The raw oracle host needs its stated ownership/timing qualification
before execution.

The guarded current-selector producer control subsequently passed all three raw
G/U numerical cases, independent FP64 spots, poisoned tails, allocation guards
and immutable input snapshots. It nevertheless regressed in both sustained ABBA
rounds: **3.951→5.797 ms**, or **0.68165x**. Thus the older decoder was a genuine
coverage gap in the historical producer tests, but replacing it does not rescue
this fixed common-barrier organization. It is closed without further variants,
full FFN or a model run. No new serving gain is claimed.

## Exact Q2 arithmetic reuse: instruction win, no operator gain

The [quad-palette control](evidence/q2-quad-palette/README.md) targets the current
production down trace's repeated affine/BF16 work. Four lanes share exact code
values without a new weight encoding or activation boundary. Repeated decoder
round/FMA constructions fall 32→8 and vector entries 360→253, at unchanged encoded
register allocation, shared-memory size and zero spills. Added cross-lane LDS
instructions reduce that net instruction-population saving to 23.1%; population
counts are not cycle predictions. Both small independent full-output/CPU/FP64,
guard and immutable checks pass. Complete down timing does not improve:
q128 1.5185→1.5286 ms and q341 3.9922→4.1110 ms. The fixed control is closed without
variants or integration. No server performance number changes.

A paired [Q2 instruction capture](evidence/q2-quad-palette/README.md#paired-instruction-trace-arithmetic-removed-exchange-dependencies-added)
subsequently verifies the dynamic reduction, with every observed wave complete
and both code objects matched. Per working wave, vector entries fall by 3,828,
but the compiler adds 864 LDS lane exchanges and 576 waits; matrix, ordinary LDS,
VMEM, scalar/control and barrier populations do not change. This is an 8.19%
net instruction-entry reduction, not a cycle saving. The unchanged complete
timing is therefore not evidence that the intended arithmetic change failed to
compile. No global idle, DDR saturation or follow-up speedup is inferred.

## Separate exact-payload architecture under compile-only qualification

The [exact Q2 palette](evidence/q2-exact-palette/README.md) moves reconstruction
into a charged producer and stores four exact BF16 values per scale group. Its
192-byte block is larger than canonical84 but smaller than full BF16 expansion.
The compiled consumer removes floating weight reconstruction and lane exchanges
at unchanged encoded register/shared-memory allocation. Crucially this is not
a free cached-weight benchmark: planned timing includes conversion and metadata
for every call, and every decoded word must be checked first. GPU correctness,
performance and admission remain untested. Template-prefix extraction reduces
this private compile to 3.62 seconds while retaining the exact current baseline
function, improving the speed of subsequent isolated checks.

The exact-palette architecture subsequently passes all 23.59 million palette
entries, all 94.37 million canonical BF16 decoded weight words, full current F32/
CPU/FP64 outputs and guarded ownership checks. Charged producer + metadata +
consumer timing nevertheless regresses: q128 **1.453→2.216 ms**, q341
**3.857→4.413 ms**, with both ABBA rounds negative. No cached-consumer-only figure
is substituted for that result. The fixed representation is closed without
integration, policy rewrite or a full model run; the 569.632-TPS baseline stands.

## Refreshed upstream lead: paired attention staging

A [bounded upstream refresh](evidence/upstream-prefill-refresh-2026-11-11/README.md)
identifies a concrete newer V-transpose mechanism. The current consumer's trace
has 640 scalar V stores per working wave; a
[paired-store compile control](evidence/fused64-paired-vstore/README.md) replaces
16 repeated halfword stores with four paired 32-bit store instructions, using
DPP exchanges and unchanged arithmetic/layout. It compiles in 0.82 seconds at
unchanged encoded register/shared-memory allocation and zero spills. Full GPU
outputs, timing and integration remain unqualified. Other inspected upstream
changes address different decode precision/shapes or scheduling fairness and
are not claimed as current-prefill speedups.

The paired V-store module control subsequently passes full bitwise production
outputs, mask/invalid/empty cases, FP64 spots and ownership checks in a2.07-second
numerical process. Sustained complete-consumer timing gives raw128+512
**14.572→14.490ms (1.0056x)**, with one ABBA round negative; raw0+512 gives
**12.576→12.110ms (1.0385x)**. Both fail the1.20x materiality gate. This real,
resource-neutral store reduction is closed without a backend rebuild or a model
run. Its module-only scope does not claim GGML packing/layout/RoPE qualification,
and the serving throughput baseline remains unchanged.

## Finite-domain reuse instead of per-expert expansion

A [universal IQ2 magnitude table](evidence/iq2-universal-magnitudes/README.md)
shares8MiB of exact half/subscale lookup data across the whole model while
retaining encoded weights. It compiles in3.47seconds but fails the initial
zero-spill heuristic: one four-byte spill, with its store/reload outside all
static CFG cycles, at unchanged encoded register/LDS allocation. This is not a
passed gate or speedup. A bounded pre-runtime exception could test that same
candidate including the once-per-CTA cost; all finite-domain/full-GU/ownership
and1.25x timing gates remain mandatory. No GPU execution or production change
has occurred, and the serving baseline remains569.632TPS.

The universal IQ2 table subsequently passes6,094,848 signed finite-domain
magnitude checks, all188.74million independently decoded weight words and the
original full-GU/FP64/ownership oracles. Its pre-runtime exception preserves the
same frozen candidate and explicitly retains the failed zero-spill heuristic.
Complete GU improves **2.289→2.182ms at q128 (1.0488x)** and
**6.159→5.933ms at q341 (1.0381x)**, both rounds positive. Sampled clocks rise
slightly within the unchanged balanced/~54W setting. This is a modest isolated
lead, not the required1.25x component gain; no integration or model run follows,
and the serving baseline remains569.632TPS.

## Real-weight qualification closes the universal lookup lead

[Prepared-checkpoint qualification](evidence/iq2-realweights-qualification/README.md)
finds a roughly 17x larger logical lookup address inventory than the synthetic
fixture, without claiming cache residency. The unchanged candidate passes all
numerical and ownership checks, but complete GU improves only **2.306→2.254 ms
at q128 (1.0228x)** and **6.060→6.031 ms at q341 (1.0048x)**. One larger-case
round regresses; both sizes fail the 1.25x gate. These are real prepared weights
with synthetic activations/routes, not active adaptive-version or server proof.
No further table variant, integration or full model run is justified by this
result. The qualified untraced server baseline remains **569.632 TPS**.

## Collective waits in expert down

[Offline collective timeline analysis](evidence/q2-collective-wait-timeline/README.md)
separates summed per-wave stalls from intervals without any recorded EXEC wave.
The retained warm filtered current-Q2 capture has **14.46% non-EXEC** within
working-wave matrix lifetimes; its sentinel-heavy full resident interval is a
different denominator. EXEC does not establish matrix-pipe utilization. Cold
current/palette captures have21.39%/19.27% over their respective matrix lifetimes,
without constituting matched latency controls. The prominent scale-load waits
map to the previously measured negative scale-word control; no duplicate
prefetch experiment or server speedup follows from this analysis.

## Sentinel-grid scheduling is not the missing large win

A [same-kernel ideal-trim control](evidence/q2-grid-trim-control/README.md)
keeps useful Q2 work and all owners identical while reducing the fixed Y769
launch to Y10/26 on sparse fixtures. Full independent numerical/ownership checks
pass, but complete kernel timing gives only **1.0265x / 1.0176x**, with one
larger-case round negative. Both fail the1.20x gate. No persistent scheduler
rewrite or server run follows from the sentinel population in the ATT trace.
This is synthetic sparse-roster evidence, not a global limit on persistent
architectures, and the569.632TPS baseline remains unchanged.

## Native FP4 pair lookup: exact, modest, not integrated

A [262,656-byte universal native-pair table](evidence/native-pair-lookup/README.md)
removes repeated native reconstruction at unchanged payload/activation precision.
Exhaustive CPU/GPU decode, full-module isolation, all native-heavy hidden/final
bitwise comparisons, FP64 spots and captured replay pass. Two ABBA rounds give
**30.446→28.623ms (1.0637x)** on the q128 uniform complete-FFN screen; hot/disjoint
are1.0959x/1.1188x. The1.20x primary gate fails, so q341/mixed followups stop without
integration or fullmodel execution. This is authentic native payload with
synthetic inputs/routes, not current adaptive server proof. The qualified
untraced baseline remains569.632TPS.

## Distinct Q_B delivery engine: resources improve, runtime does not

A [fixed upstream Q_B control](evidence/external-wmma-qb/README.md) compiles to
120logicalVGPRs/32,256B LDS/no spills and interleaves raw-buffer prefetch with
WMMA. Full67.1M-word/FP64/immutable/guard gates pass, but complete adapter
**11.882ms loses to rocBLAS8.982ms**, and raw GEMM8.418ms loses to6.684ms.
No tuning/integration/model run follows. The related
[macro-fusion gate](design/qb-attention-fusion-tiling-gate.md) identifies the
conflict between query-wise weight reuse and head-wise KV reuse, before any
projection-attention rewrite. A refreshed libstrix HEAD has no csrc delta.
The current qualified untraced server baseline remains569.632TPS.

## Exact work elimination: actual saved inputs

A [CPU census of the real layer8/position2048 snapshot](evidence/actual-prefill-exact-reuse/README.md)
validates all49,152 routes/descriptors and finds zero zero-weight routes and
zero repeated or all-zero complete input rows in either8192-row BF16 plane.
No full-row memoization or zero-route rewrite is justified by this sample.
Hypothetically dropping the weakest1/2/3 experts removes median13.41%/27.58%/
42.78% routing mass; this is not output error or a quality prediction.
No approximate pruning is implemented, and no full128K or TPS extrapolation
is made from this single historical band. Production remains unchanged.

## Q_B output profile and coalesced BF16 ablation

A [complete unchanged-kernel ATT and five-arm control](evidence/external-qb-output-profile/README.md)
finds2.333LDS loads/WMMA and a large recorded-wave store tail, without translating
those observations into exclusive wall savings. Reusing the admitted LDS space
for coalesced C staging and separating BF16 output from F32 accumulation passes
all full67.1M-word bitwise/FP64/guard/immutable gates. The external complete
adapter improves **11.800→8.705ms (1.3556x)**, while fastest same-run vendor is
**9.026ms (only1.0369x)** and one window regresses. The1.20x gate therefore fails;
no integration or server benchmark follows. A same-tile fixed-dimension entry
is compile-only,7.59% fewer static entries with unchangedVGPR/store count, and
is not credited as measured performance. Server baseline remains569.632TPS.

## One profile-selected wider dense tile

The [3×6-fragment Q_B reuse control](evidence/external-qb-reuse-tile/README.md)
reduces compiled steady LDS loads/WMMA from2.333 to1.000 with no spills, at
245logicalVGPR/55,296B LDS. All full-bitwise/FP64/guard/immutable gates pass,
including its new partial-M tail. It reaches27.217usefulTF/s in its BF16-output
kernel, but the complete8.645ms adapter is only1.0374x same-run rocBLAS8.969ms.
All six paired windows favor it; magnitude still fails1.20x. No integration,
further tile sweep or full-server run follows. Reduced modeled source bytes
are not measured DDR savings. The569.632TPS baseline remains unchanged.
