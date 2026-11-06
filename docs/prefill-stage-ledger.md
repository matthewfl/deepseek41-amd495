# Four-stream128K prefill: current stage ledger

## Latest empirical decision

The packed native decoder completed its fixed GPU qualification: exact decode,
hidden/final outputs, replay, immutability and FP64 checks pass. Complete FFN
speedups are 1.05070x at q128 and 1.07652x at q341; mixed rosters are near unity.
It fails the 1.20x gate and is closed without integration. See
[the qualification](evidence/native-packed-bf16-qualified/README.md).

The IREE Q_B compiler probe passed compilation and numerical qualification,
but its default generated kernel measured 11.799 ms versus 7.097 ms for the
current rocBLAS path (14.560 versus 24.209 TFLOP/s). Both paired rounds lose;
it is not integrated. See the [complete result](evidence/iree-qb-compile-first/README.md).
The unchanged-kernel trace completed with 204 complete waves. It confirms
long K-stage frontiers, but the relevant packet was already prefetched across
32 matrix instructions. The retained rocBLAS trace needs less in-wave lead;
there is no supported simple earlier-prefetch fix. The default compiler campaign
is closed without integration or a tuning sweep. See the
[phase and load-context decision](evidence/iree-qb-phase-decision/README.md).
The next evidence review returns to routed FFN, using retained late-context
route histograms and existing counters before choosing a new kernel experiment.

## Current decision

Validated full-server throughput remains 569.632 aggregate TPS (previous best 573.333),
below the 1000 TPS goal. HC fusion is disabled by default and its campaign is
stopped after the failed model screen and limited measured benefit.

The [K32 sequential compact-GU experiment](design/compact-gu-k32-sequential-source-gate.md)
targets the profiled synchronization of resident waves at K-stage frontiers.
Canonical CPU decode checks pass 335.5 million BF16 words. Compiled GATE/UP
use 152/153 VGPR, 20480 B LDS and no private memory; the actual HIP resource query
predicts 3 blocks versus 1 for the current 253 VGPR / 55296 B fused kernel. Existing
function instructions remain equivalent after verified constant-address
relocations. All numerical GPU checks passed, including fresh post-timing F32
and gate outputs. However, the complete two-pass operation regresses from
2.335 to 2.876 ms at 128 routes/expert and 6.175 to 7.125 ms at 341 routes/expert.
Both paired rounds lose at both sizes; the experiment is closed without
integration or variants. See its [final receipt](evidence/compact-gu-k32-sequential/result.json).
Predicted occupancy did not establish a throughput gain or achieved residency.

The [untraced CPU audit](evidence/untraced-cpu-load-audit/README.md) closes the
five-hot-core lead: earlier and latest runs average 0.945 and 0.959 CPU cores.
The retained instrumented profile attributes substantial CPU work to SDK queue
interposition. No large avoidable production host-spin cost is established.
The [bounded K32 trace](evidence/compact-gu-k32-sequential-att/README.md) confirms
peak recorded waves increased from 4 to 10 for each projection. Barriers per
wave increased from 177 to 337 in EACH of the two projection passes, while
each pass does half the original wave's matrix work. Stage-frontier intervals
shrink, but twice as many stages and both passes outweigh that improvement.
These are sampled wave observations, not whole-device utilization or CTA counts.
The capture's full-output mode differs from hidden-only timing; stage-cadence
conclusions do not convert its epilogue into a performance comparison.

The [Q2 resource revalidation](evidence/q2-big-xor-lds-revalidation/README.md)
corrects the earlier compile-only rejection: the native HIP API predicts two
blocks per multiprocessor for the retained padding-free XOR layout versus one
for the exact current production kernel. This is a capacity prediction, not
measured residency or throughput. Current baseline instructions match the
retained baseline; the candidate adds integer address work but no extra matrix
pass, global traffic or barriers.

The [fixed complete-operation test](evidence/q2-big-xor-lds-qualified/README.md)
completed normally (original handle 95360).
Both route counts passed full F32 baseline/candidate bit equality, independent
canonical Q2-to-BF16 CPU reference, FP64 spots, poison/tail/guard and immutable
owner checks before and after timing. The predeclared 1.20x integration gate
failed: speedups were 0.99821x at 128 routes per expert and 1.04963x at 341.
The two paired rounds agree at each size. No integration, source variants or
new full-model run follow from this result; production remains unchanged.
Raw evidence is `~/.cache/ds41-runs/q2-xor-module-host-v1`.

The [single q341 instruction trace](evidence/q2-xor-q341-att/README.md)
completed normally with numerical and integrity checks passing. Recorded real-wave
overlap rose from six to eight on the selected CU/SIMD. In matched full-WMMA
classes, median stage-frontier intervals shortened but wave lifetimes grew.
The four selected packet-wait fields remained approximately 56,300 raw ticks per
full-work wave. These are overlapping diagnostic fields, not exclusive wall-time
or achievable saving. No substantial additional prefetch campaign is supported.
The fixed Q2 candidate is closed without integration or further variants.

The [current GU dependency analysis](evidence/canonical-gu-dependency/README.md)
reuses the retained canonical instruction trace. No single measured wait dominates,
and sampled issue gaps cannot be identified as compute-ready device idle.
The historical same-kernel whole-weight-path ablation already exists; its old
1.435x synthetic result must not be transferred onto the newer selector decoder
or repeated as a new experiment.

The detailed current full-server profile has completed normally. See the
[readable current report](current-four-stream-profile.md) and
[correlated attribution](evidence/current-selector-full-profile-attribution/README.md).
All 663569 kernels matched unique HIP correlations. The instrumented 1070.785 s
HTTP interval contains 1016.448 s of recorded kernel union and 54.337 s outside
that union. Dense GEMMs total 273.941 s; compact/native routed GU/down total
359.514 s. The run's pressure, clock and expert-cache histories differ from the
untraced baseline, so its 489.630 tokens/s is not a clean regression comparison.
Validated untraced throughput remains unchanged.

The distinct native FP4-to-BF16 direct encoding candidate passed its exhaustive
CPU proof but failed the private compile instruction-reduction gate. A favorable
normal-path region has 132 instructions / 112 VALU entries versus 131 / 85 in
the baseline: integer construction offsets the removed F32 multiply and software
rounding. GU allocation is unchanged; down kernels require five additional
VGPRs each, with unchanged LDS and no spills. All 255 non-native bodies are
preserved after verified constant relocations. This implementation is closed
before GPU qualification, with no integration or speedup/slowdown claim. This
is not a universal rejection of exact direct BF16 encoding.
A separate packed-register-table source gate also passed all 65536 pair/exponent
CPU cases, but its charged straightforward operation budget did not establish
the required reduction. It was closed without compilation or GPU execution;
see [the packed source receipt](evidence/native-packed-bf16-source-gate/README.md).

## Current PREP diagnostic qualification

The standalone end-of-128K PREP v3 fixture passed four-call numerical/state
repeatability checks and a short kernel/API trace, but **does not qualify as
production dispatch coverage**. Its synthetic metadata omitted the loader-derived
`shared_comp_cache` flag. This forced the layer9 consumer through a dense causal
mask fallback: approximately 51ms of host gaps plus a 554.7MB F32 mask and its
277.3MB F16 representation. Production derives this flag from the KV source map;
shared-cache consumers derive visibility from query positions instead of the
source's already-published frontier. These diagnostic timings cannot establish
a production saving or change the server TPS reported below. The frozen evidence
is in `~/.cache/ds41-runs/current-prep-packet-v3`; corrected derived metadata must
be qualified before choosing an optimization from this fixture.

The [corrected v4 diagnostic](evidence/current-prep-packet-v4/README.md) now
passes production shared-cache dispatch checks, numerical/state replay and a
short kernel/API trace. Restored untraced PREP takes194.108ms at source8 and
79.327ms at consumer9. Traced source8 indexer scoring takes92.703ms and top-k
26.392ms; consumer9 reuses its selection, with no scoring or dense-mask fallback.
Both use fused64 attention (main kernels16.679/17.042ms). The largest restored
consecutive-kernel gaps are0.671/0.436ms, so this fixture does not expose a large
host-serialization opportunity. These are individual synthetic end-of-128K
packets, not new full-server throughput measurements. The indexer is the next
instruction-level diagnostic; its older full-run43.271s scoring budget alone
cannot close the396.110s saving required by the latest production run.

## Qualified F32 HC component control

The [F32 RMS/coefficient control](evidence/hc-f32-rms-dot-qualified/README.md)
passes actual-weight numerical/FP64/extreme-input checks, captured replay,
guard bands and workspace refunds. Normalization plus projection measured
4.4240→2.7432ms (1.613x); complete HC-pre with the unchanged Sinkhorn/split and
previous-coefficient collapse measured6.3611→4.73285ms (1.344x). Both paired
rounds agree in direction. These are component measurements, not integrated
PREP or full-model results. The approximately2x stage aim was missed.

An initial fixture incorrectly forced `GGML_PREC_F32`, which, with the saved
MMB split flag, selected an approximate baseline absent from production HC.
That result is excluded. The corrected baseline preserves production's default
precision metadata, and all original numerical thresholds remain unchanged.
The new kernel retains F32 operands/arithmetic but reassociates normalization
and dot reductions. Next steps are instruction profiling of this positive
control and a guarded backend-fusion design; production defaults and the
569.632TPS server measurement are unchanged.

The [profile-driven coefficient packet](evidence/hc-f32-rms-dot-packet/README.md)
subsequently measured2.84590→1.42179ms for the fused stage and
4.78919→3.20482ms for complete HC-pre, with bit-exact old/new partials and
outputs. Its24 independent coefficient loads precede the FMA loop; compiler
VOPD pairing also changes, so the gain is not attributed solely to VMEM.

The [actual backend fusion qualification](evidence/hc-f32-backend-qualification/README.md)
then measured native RMS/GEMM4.42367→1.41768ms (3.120x) and complete
HC-pre6.36612→3.20380ms (1.987x). Registered-function identity proves the two
fused kernels execute in the eligible graph and are absent from six excluded
cases. FP64/extreme-input, changed-input capture/replay, immutable-input and
refund checks pass. Two initial observer failures concerned naming external
BLAS nodes and the HIP registered-symbol key; they reached no timings and are
preserved separately. Full-PREP and multi-layer stager qualification remain
required; the optimization is opt-in and no new server TPS is established.

The [full PREP cross-arm control](evidence/current-prep-packet-hc-f32/README.md)
now passes20 packets with exact cache/carrier/counters/journals and the
predeclared HC output gates. This synthetic fixture happens to produce equal
HC outputs; actual-weight component error is reported separately above. Its
trace proves two fused partial kernels plus two finish kernels in every ON
packet and none OFF. HC-pre kernel phases fall from approximately6.4–7.0ms to
3.1–3.5ms; attention cost is similar. Untraced source8 packet wall
194.6275→193.051ms is inconclusive amid drift, while consumer9
78.2015→71.417ms improves1.095x consistently across both paired rounds.
These local results do not establish a full-server gain. Multi-layer stager
carry/cancellation/restart qualification is the remaining integration gate
before a full-model measurement.

The subsequent [multi-layer diagnostic](evidence/hc-f32-stager-source-plan/on-diagnostic-failure-receipt.json)
**fails qualification**. The HC-disabled baseline first fails its independent
serial-versus-cohort comparison at layer1's live raw-KV ring; this is not dead
compressor scratch. A separate candidate-versus-baseline cohort diagnostic then
fails earlier, at the first layer0 canonical residual: NMSE1.4477e-7 exceeds
1e-7, and maximum absolute error0.003154 exceeds the unchanged0.001094 bound.
This second failure is candidate-specific and cannot be explained away by the
baseline's later failure. Cancellation/restart qualification was not reached.
The component speedup remains measured, but the fusion remains disabled by
default pending causal numerical diagnosis; no full-server gain is claimed.

The [object-bank provenance audit](evidence/hc-selector-bank-provenance/README.md)
also finds that the private HC test library contains the older MMB object,
omitting the selector optimization present in the latest server benchmark.
All233 historical non-MMB objects match; the repair requires replacing only
MMB at link time while retaining the two HC replacements. Previous HC-only
and PREP tests remain local measurements against their documented bank, not
qualification of a library containing all current server optimizations.
Composition and FFN qualification must precede a new server measurement.

The composed library now passes the existing full FFN qualification: exact
1.905GB cross-process reference, selector dispatch identity, captured replay,
ten guards, immutable inputs and workspace refunds. All234 link-input hashes
remain unchanged. This resolves the object-bank regression, not the HC
numerical failure. The qualifier has no timing windows and establishes no
FFN or server speedup.

The [first-boundary causal diagnostic](evidence/hc-f32-stager-causal/README.md)
locates the error growth across routed FFN: collapsed input NMSE6.4e-14 versus
FFN output3.2e-7. HC mix itself is closer to independent FP64 spots in the
fused arm (approximately1.4e-14 NMSE versus3.2–6.6e-12 in the baseline).
This is evidence against an intrinsically less accurate HC calculation, but
does not establish model quality or distinguish changed routing from activation
quantization. The original residual gate still fails; matched routing metadata
was not persisted before that failure. A targeted metadata export and a separate
predeclared model-quality screen are needed, rather than silently relaxing the
failed synthetic gate.

The [routing/activation follow-up](evidence/hc-f32-stager-routing/README.md)
finds identical expert IDs, descriptors and per-expert row mapping at that
boundary. Only0.0101% of compact BF16 input words differ; tokens containing
those differences account for99.999993% of FFN output squared error. The
observed amplification is localized to crossing existing activation-rounding
boundaries, rather than incorrect expert selection or row mapping. This does
not establish full-model quality; the failed numeric gate remains recorded.
Further increasingly fine microprobes are not justified by this evidence.

The [structural continuation diagnostic](evidence/hc-f32-stager-structural/README.md)
completed all31 OFF boundaries, cancellation/restart and zero outstanding
tickets, while retaining26 numerical-gate failures. ON stopped at the third
boundary because layer1 learned indexer selection differed (130 bytes, not
130 established IDs). The ON values were not saved, so set overlap is unknown.
This is not proof of an invalid selection: earlier neural inputs already differ,
and learned selections are input-dependent. A semantic continuation diagnostic
must distinguish those quality comparisons from input-independent ownership,
range, mask, generation and retirement contracts. ON cancellation/restart
coverage remains incomplete; no full qualification is claimed.

The [semantic lifecycle diagnostic](evidence/hc-f32-stager-semantic/README.md)
subsequently completed all31 boundaries, cancellation/restart and zero
outstanding tickets in BOTH arms, with independent per-arm routing coverage,
selection validity, source generation, format authority and owner checks.
It retains26 OFF and135 ON quality failures and returns quality-failure status;
it is not a numerical PASS. Of43,068 observed selected-token sets,42,494 retain
both entries,571 retain one and3 retain neither. Actual-model logit quality
remains the next independent gate before integrated timing.

The first actual-model screen stopped during baseline allocation, before
owner freeze or any logits were produced. Its OFF process exited1; ON was not
started. The profiler launch put its bundled HIP/HSA runtime ahead of the
native runtime used by the successful server, and the test used monolithic
startup rather than the server's paged startup. These are configuration
confounds, not evidence about HC quality. The next screen must preserve the
production runtime identities and review startup placement before retrying.
The prepared `four128k-hc-f32-composed-v1` benchmark remains blocked by its
explicit pending-quality receipt; no new full-server timing has run.

The [native-runtime actual-model screen](evidence/hc-model-quality-screen/README.md)
has now completed with identical frozen expert fingerprints, passing owner
checks and immutable runtime/payload identities. Both arms exit normally.
The systems2049 case is fallback-only and bit-exact; science4097 exercises42
fused HC pairs over2048-row layers0–20. Thus only16 of32 distributions actively
test the fusion. All32 top1 predictions match, but six predeclared numerical
criteria fail. Active-case mean KL is0.007332, mean TV0.03959 and mean heldout
NLL increase0.01619nats (maximum0.30390). These are comparisons with the same
quantized baseline, not a full-precision DS reference or general semantic eval.
The failed screen is retained without threshold changes. HC remains opt-in,
and the prepared integrated benchmark remains pending; no throughput gain has
been qualified. Further HC quality work must be weighed against its limited
whole-server saving, while larger profile-driven mechanisms remain necessary.

Decision: stop further HC qualification for now. The
[eligible-operation cost audit](evidence/hc-model-quality-screen/next-decision.md)
joins actual HIP correlations to the eligible science prefill scope: RMS/dot
205.191→52.615ms saves152.576ms, only1.20% of that case's OFF prefill marker.
This is a small profiled diagnostic, not a128K saving forecast. The2049 case
has no eligible band because the planner merges its final one-row tail into
one2049-row band, outside the exact2048 matcher. No more full-model/FP64 HC
tests or integrated timing are justified by the present benefit evidence.
The opt-in code and failed screen remain available; defaults stay OFF.

The [current fused64 LDS-lookahead control](evidence/fused64-lds-lookahead/README.md)
successfully moves operand loads ahead of independent WMMA in emitted ISA,
but needs197 logical VGPR versus188 currently and the predeclared192 limit.
It preserves LDS size and has no spills, yet fails the resource gate. No GPU
timing or numerical qualification was run; the rejected implementation is
retained only as an evidence patch. Production attention source is unchanged.

Subsequent resource revalidation finds the HIP occupancy API predicts one active
512-thread block for BOTH188- and197-register kernels. The192 cutoff was
therefore not proof of an occupancy loss. After explicitly amending that gate
before timing, one complete-operator ABBA control passes numerical/FP64,
ownership and captured replay tests but regresses20.1953→23.8112ms
(17.90% more latency). Both paired rounds lose. The lookahead is now closed
on measured performance, without integration or further variants.

The latest completed [production-selector lightweight profile](evidence/four128k-selector-prepare-timing/README.md) measured **569.632 aggregate TPS / 920.398 seconds**, processing524288 fresh tokens and zero cached tokens. All processes exited0 and frozen source/runtime hashes matched. The previous best full-model result remains **573.333TPS /914.457s**; the latest run does not improve end-to-end throughput. Its packed FFN span is22.464s shorter, while preparation is26.355s longer. These separate runs do not isolate causality or normalize adaptive selections/cache state.

|Latest lightweight phase|Seconds|HTTP wall fraction|
|---|---:|---:|
|Member preparation|520.419|56.54%|
|Packed FFN graph compute|364.012|39.55%|
|Member finish|25.255|2.74%|
|All remaining phases|10.712|1.16%|

Within preparation, the graph containing projections, indexer and attention takes368.804s; HC attention prelude41.322s, HC attention postlude9.274s, HC FFN prelude46.602s, other engine work46.175s and stager work outside engine counters7.575s. Attention graph construction/allocation is only0.666s. Thus graph construction is not the large missing opportunity. The Engram-apply diagnostic32.179s is nested, not another additive stage. Reaching1000TPS requires saving396.110s from this run. These are owner-thread wall spans at existing synchronized boundaries, not isolated kernel or DDR measurements.

The previous [lightweight wall profile](evidence/four128k-lightweight-wall/README.md) measured573.333TPS/914.457s: preparation494.064s and packed FFN386.477s. Preparation includes GPU execution. Neither lightweight run supplies detailed per-kernel attribution; the older traced tables below retain their own measurement scope.

The earlier timer-free **untraced** control achieves **571.497 aggregate fresh
tokens/s**, taking **917.393s** for four fresh131072-token prompts (524288total,
zero cached). [Completed same-binary control](evidence/four128k-untraced-control/README.md).
The target1000TPS/524.288s remains open: **393.105s less wall /1.750x further
throughput** is required.

The detailed component tables below describe the separate **traced497.182TPS**
run (1054.520s). Removing tracing measured14.95% higher throughput with the
same frozen bfbfe642 binary and prompts; this is a measurement correction, not
a new kernel optimization. No per-kernel trace exists for571.497TPS, so the
old stage seconds must not be rescaled and called untraced measurements.

[Completed traced profile and receipts](evidence/four128k-prefetch-copies-profile/README.md).
Capacity401408x4,2048rows/member, exact indexer, activation precision, adaptive
policy and balanced power are unchanged. The traced run improved6.60% over its
prior traced466.407TPS baseline. Adaptive selections/cache state still differ
between the traced and untraced control; full caveats are in the control report.

## Traced component times and target allocation

|Component|Traced s|Traced wall fraction|Target s¹|Traced useful TFLOP/s|Target useful TFLOP/s¹|
|---|---:|---:|---:|---:|---:|
|Routed FFN including prep/combine|408.805|38.77%|203.250|11.02|22.17|
|Dense GEMMs|253.155|24.01%|125.864|15.29|30.75|
|Attention|118.981|11.28%|59.155|6.87|13.81|
|Indexer scoring|43.271|4.10%|21.514|10.71|21.55|
|Other GPU operations|182.974|17.35%|90.971|—|—|
|Outside GPU kernel union|47.334|4.49%|23.533|—|—|

¹ Proportional accounting: scale each current duration by497.182/1000. This
closes524.288s but is **not an achievable forecast** or a requirement that every
component improve equally. Useful FLOPs count multiply-add as two and exclude
codec, reductions, softmax, padding and address/control instructions. They are
not hardware TOPS utilization. GPU union is1007.186s; outside-kernel time47.334s.
The captured family and phase unions close without overlap.

Routed FFN includes expert input/grouping, compact gate/up and down, native
expert computation and final combination. Dense covers attention projections,
shared FFN, routing, HC coefficients, Engram and compressor/index projections;
it mixes BF16 and true-F32 work. Attention includes packing, selected QK,
softmax, PV and inverse RoPE. Indexer scoring selects history candidates before
separate top-k selection.

The [complete dense-role census](evidence/latest-dense-role-census/README.md)
accounts for all 87,647 dense dispatches. The largest roles are:

|Dense projection role|Seconds|Full-wall fraction|Useful TFLOP/s proxy|
|---|---:|---:|---:|
|Attention output B|50.872|4.82%|17.49|
|Grouped attention output A|44.406|4.21%|16.03|
|Attention query expansion (Q B)|43.625|4.14%|20.40|
|HC coefficient projections, true F32|34.888|3.31%|0.612|
|Shared FFN gate/up|25.342|2.40%|19.75|
|Engram WKV|19.343|1.83%|17.05|
|Shared FFN down|11.810|1.12%|21.19|
|Attention query compression (Q A)|7.446|0.71%|18.68|
|Indexer query projection|6.106|0.58%|2.75|
|Remaining dense roles|9.316|0.88%|Mixed|

These are subsets of the 253.155s dense bucket, not additional runtime. Rates
use the source useful-dot census; they are not per-dispatch issued work or
hardware utilization. Ordinary large projections already sustain roughly
16–21 useful TFLOP/s. The low-rate true-F32 HC and F32-output indexer paths
must be assessed separately from those BF16 matrix kernels.

|Other GPU subset|Seconds|Full-wall fraction|
|---|---:|---:|
|Precision/layout conversion|63.345|6.01%|
|Hyperconnections|39.490|3.74%|
|Copy/fill including CONCAT|29.043|2.75%|
|Normalization|26.235|2.49%|
|Selection|16.246|1.54%|
|Other RoPE|3.550|0.34%|
|Unclassified|5.065|0.48%|

The conversion population is dominated by four named kernels:

|Conversion|Calls|Seconds|Full-wall fraction|
|---|---:|---:|---:|
|MXFP8 weights to BF16|68,111|17.646|1.67%|
|BF16 results to F32 storage|76,147|14.878|1.41%|
|F32 to BF16, generic|40,352|13.984|1.33%|
|F32 to BF16, vector|36,591|12.910|1.22%|
|Remaining conversion kernels|14,937|3.927|0.37%|

[Machine-readable current conversion census](evidence/four128k-prefetch-copies-profile/conversion-breakdown.json).
The first row includes repeated decoding of immutable dense weights, but even
removing its entire cost saves only 17.646s. The other rows include required
rounding and graph storage boundaries; they are not automatically removable.
The [existing rematerialization audit](evidence/dense-constant-rematerialization/README.md)
explains ownership and capacity requirements. It is not a new large-gain strategy.

These subsets sum182.974s and must not be added to Other GPU a second time.
CONCAT now has14939 visible GPU dispatches/5.723s, classified as copy work.
The total kernel count rises660704→663363 even while wall improves; replacing
untraced copy API service with GPU kernels changes the trace population.

## Traffic, bandwidth and memory

|Stage|Source-proxy traffic|Source-proxy GB/s while active|Physical DDR bandwidth|
|---|---:|---:|---|
|Routed FFN|32.185–70.057TB conditional main-tensor payload|78.73–171.37 conditional logicalGB/s|Unmeasured|
|Dense GEMMs|62.503TB|246.9|Unmeasured|
|Attention, fused subset|4.570–10.664TB conditional main operands|43.32–101.07 over105.508s subset|Unmeasured|
|Indexer scoring|9.525TB|220.1|Unmeasured|
|Other work|Unknown|Unknown|Unmeasured|

The [current fused-attention source census](evidence/fused64-traffic-current/README.md)
covers105.508s of118.981s: Q pack, fused consumer and inverse RoPE. Its
source-lane main-operand interval includes0–640 valid KV rows/query; metadata
and coefficient occurrences are separate. The13.472s fallback remainder
stays unknown. These are neither measured cache requests nor physical DDR.

The FFN interval assumes complete valid nonzero routes; it is not an exact
per-format census. All rates in this table use the corresponding **older
traced** durations above, not the latest untraced macroprofile. Across the
whole older trace, counted useful dots total approximately9.655PF, or9.16
usefulTFLOP/s averaged over1054.520 seconds of wall time. This omits substantial
non-dot work and is not total issued operations or hardware TOPS utilization.
Stage rates are weighted by duration, never added together.

The [current routed-FFN traffic audit](evidence/routed-ffn-traffic-current/README.md)
now verifies all 1305 bulk operators. Fixed input preparation accounts for
434.544GB over4.618s. Combine has434.544GB known shared/output payload plus
conditional routed reads up to1.304TB over15.602s. Under complete, valid,
nonzero-route assumptions, the entire FFN main-tensor payload is bounded at
32.185–70.057TB over408.805s (78.73–171.37 logicalGB/s). This is a conditional
representation-level bound, not measured requests or DDR. Exact per-format
matrix totals remain unknown without the per-call expert rosters. Repeated
activation/hidden reads are the largest logical term in the separate histogram
sample; existing alias controls show why this does not imply proportional
removable runtime.

These are source requests potentially served from caches, not physical DDR.
Sum bytes and matching disjoint durations before dividing; never sum GB/s.
The validated245.314GB/s read-stream reference is not a mixed-read/write roof.
[Cache-domain calibration](evidence/gcea-cache-request-domain/README.md) shows
785–807GB/s cached requests versus243.7GB/s large-footprint, so GCEA requests
cannot simply be renamed DDR bytes. The obsolete routed and two-pass attention
proxies are intentionally excluded. Current byte definitions and conditional
allocation arithmetic are preserved in the profile stage-targets.json.

### Independent low-rate firmware read estimate

The [SMU pulse/integral gate](evidence/sensor-integral-gate/README.md) supplies
an independent memory observation for a **separate model-free complete FFN**,
not retroactive physical-byte attribution to the full-model trace above.
Its known64.425GB streaming pulse integrates to66.168GB after background
correction. Eight unchanged canonical FFNs, spaced two seconds apart to keep
the filtered sensor below its ambiguous high range, estimate7.856GB read
per FFN. Observed background/edge bounds are broad:4.940–8.396GB.

| Fixture quantity | Estimate |
|---|---:|
| Packed rows / streams |8192 / four2048 members|
| Mean complete FFN GPU event time |281.185ms|
| Firmware readmetric bytes per FFN |7.856GB (4.940–8.396)|
| Readmetric bytes divided by FFN active time |27.94GB/s (17.57–29.86)|
| Useful routed + shared + router matrix dots |4.091TFLOP / FFN|
| Useful matrix dot rate |14.55TFLOP/s|

The rate divides an integral-derived byte estimate by active GPU time; it is
not the approximately0.5Hz duty-cycle bandwidth. Dots omit activation, codec,
normalization, selection and control instructions. The fixture has336 compact
and48 native expert owners, with9425/49152 native routes, not the full model's
adaptive roster. Sleeping between calls can alter caches/clocks. Prebaseline
settling and unknown firmware semantics prevent an exact DDR or instantaneous
stage-bandwidth claim; writes are not calibrated. Nevertheless, these data do
not support treating this fixture's complete FFN as a saturated245GB/s read
stream. No performance gain or full-model TPS rescaling follows.

|Memory owner|Reported size|Scope|
|---|---:|---|
|Startup weights|152.130GiB|Includes142.383GiB baseline expert payload|
|Additional expert versions|3.519GiB|Sampled physical peak|
|Execution workspace|11.753GiB|Sampled physical peak;17.248GiB admitted|
|KV cache|4.805GiB|Reported cache allocation|
|Process swap|0GiB|Sampled peak|

Different lifetimes/scopes prevent treating this as a measured additive peak.
Engram tables stay on NVMe. All7680 baseline groups remain resident with no
demand-load waits/reclaim/reload. Memory policy can pause optional promotions.

## Hardware observations during the traced run

[Read-only telemetry](evidence/four128k-prefetch-copies-profile/telemetry-summary.json)
contains 70 observations inside the measured wall, approximately 15 seconds
apart. Median reported GPU clock is **1.5225GHz** (mean 1.5134GHz), reported
power is **53.986W** median, and GPU busy is **99%** median. These are sparse
sysfs observations, not per-stage measurements or active-cycle integrals;
GPU busy includes stalled kernels and does not measure arithmetic utilization.
The power sensor scope is not assumed to isolate GPU power. Power mode is unchanged.

For context, the [conditional RDNA BF16 WMMA construction](evidence/iq2-mixed-instruction-roof/README.md) `20.48*f_GHz`
would give 31.18TFLOP/s at that sampled median clock. This is neither a measured
mixed-operation ceiling nor a basis for normalizing individual kernel timings.
The advertised roughly50TFLOP/s therefore cannot simply be used as a measured
sustained ceiling for this run. The raw register-only controls and current
serving kernels have different instruction mixes, operand delivery and clocks.

## Observed gains and their limits

Outside traced kernels falls88.052→47.334s. Native FFN falls109.096→96.792s;
BIG native GU falls67.563→56.229s, consistent with its qualified packet-prefetch
control. Compact GU193.433→182.924s and dense257.430→253.155s also improve
without kernel changes, so the wall saving cannot be causally assigned to a
single patch. Attention is118.635→118.981s; indexer40.951→43.271s. The journal
native-route fraction26.960%→27.096% is similar but not a full invocation census.
No same-binary repeat normalizes clocks, cache state or adaptive selections.

Integrated changes and independent correctness evidence:

- [Aligned CONCAT](evidence/concat-owner-floor-gate/README.md): native/mapped
  byte-exact, capture/replay and maintained-stager qualification.
- [Direct indexer score input](evidence/indexer-direct-topk/README.md): unchanged
  scores/top-k, source immutability, another reader and full serving-state match.
- [Direct owned HC-collapse result](evidence/hc-collapse-direct/README.md): only
  fresh contiguous F32 mode6 output bypasses CONT; no HC arithmetic changes.
- [Native BIG prefetch](evidence/native-raw-prefetch/README.md): raw packet/scales
  issue before current WMMA; no workspace, no spills, exact hidden/final values
  and matched full serving-state dumps.

Generic CPY is [deferred](evidence/cpy-forty-mib/README.md): its large motivating
callers are eliminated, no remaining current large eligible caller is proven,
and its1MiB floor regressed. [FP32 HC Lt](evidence/hc-f32-library-control/README.md)
is a1.49× library-only candidate with an11.6s conditional ceiling; it is not in
this serving result. Failed controls remain documented rather than enabled.

## Architectural decisions

### Trace-backed expert staging diagnosis

The [actual-operand raw-WMMA comparison](evidence/raw-wmma-actual-repeatability/README.md)
measures 34.37TFLOP/s versus 37.13TFLOP/s for the synthetic dyadic operands,
with identical device instructions. This is a register-only diagnostic, not a
deployable GEMM roof or model-accuracy qualification. Its captured output is
checked for repeatability; the original strict CPU recurrence check remains
failed and explicitly retained.

[Raw versus expert instruction traces](evidence/raw-wmma-actual-att/README.md)
show the same median pooled successful-WMMA issue interval of 17 raw ticks.
The expert kernel has much longer intervening gaps. Many occur with all four
recorded resident waves waiting to reach their next K64 matrix stage, rather
than only at cohort turnover. The independent
[K traversal census](evidence/iq2-weight-only-runtime-arm/timeline/frontier-by-k.json)
shows these gaps persist throughout the first invocation.

A [later-call capture](evidence/iq2-weight-reuse-warm-att/README.md) then selects
exactly full call92 and weight-reuse call98 from the frozen fixture. Its
per-wave K64-frontier median is 6019 ticks full versus 1470 with weight reuse,
close to the first-call 6051.5 versus 1420. Thus the typical gap is not confined
to the first invocation; some extreme cold tails do shrink. Numerical and
immutable-input checks, captured-code identity and all observed complete-wave
checks pass. This later context follows about 250ms of fixture GPU work, not
seconds of steady-state operation.

The next architectural candidate must address **combined weight delivery,
decode and publication between compute bursts**, while retaining sufficient
compute waves and operand reuse. Existing early-load, expanded-table and
producer/consumer-ring negatives still apply. The trace alone does not justify
random delays, another tile sweep, or multiplying a sampled gap ratio into a
serving-throughput forecast. Tick frequency is uncalibrated; only one WGP/SIMD
is observed, with differing wave populations and register allocations across
raw and expert controls. No production change or TPS gain follows yet.

### Qualified decoder candidate, not integrated

The [selector-codebook control](evidence/iq2-selector-codebook-gu/README.md)
keeps original IQ2 expert storage and uses 6KiB of immutable lookup tables to
avoid repeated byte-selector/sign-mask construction. Its bounded decoder ISA
has 235 VALU encodings versus 704, with unchanged 253 VGPR, 55296-byte LDS,
zero private storage and unchanged matrix arithmetic. Both kernels already
used vector LDS stores; that is not a new saving.

| Nonperiodic synthetic fixture | Baseline complete GU | Selector complete GU | Speedup |
|---|---:|---:|---:|
| 128 routes/expert |2.689ms|2.444ms|1.100x|
| 341 routes/expert |7.229ms|6.357ms|1.137x|

All full F32 and BF16 outputs match baseline and independently CPU-decoded
weights, with poisoned-output, FP64 spot and immutable-input checks. Each
case uses matched three-second warmups and eight one-second ABBA windows;
round drift limits the headline's precision. These are whole GU timings, not
decoder-only timings or complete mixed-FFN/model performance.

The [paired candidate trace](evidence/iq2-selector-codebook-gu/att/README.md)
retains both raw-packet and new table-lookup dependencies. Its stage-frontier
median does not improve (6587.5 to 7101.5 raw ticks); fewer decoder instructions
must not be called a measured staging-latency reduction. Runtime phase and
population differences affect the matrix-issue distributions even with
identical vector instruction/register sequences. A
[complete mixed-FFN control](evidence/selector-codebook-full-ffn-plan/README.md)
has now passed all output/intermediate/journal/poison/immutability/refund checks:
278.193 to 267.867ms, 1.03855x, in four two-second ABBA windows. Only compact
BIG GU changes. This is a small complete-operator gain with measured drift,
not an end-to-end serving result or the main route to 1000TPS. Capture/replay
and maintained stager qualification remain outstanding.

The profile-motivated [6KiB LDS-table control](evidence/iq2-selector-codebook-gu/lds-control/README.md)
is closed negative: 2.1% slower at q128 and 3.7% slower at q341 than the global
selector codebooks, with all numerical checks passing. It replaces steady
global lookups with LDS without spills or increased register allocation, but
adds LDS traffic and has other small lowering differences. Visible VMEM waits
were not proof that this substitution would improve the whole kernel. No LDS
variant is enabled. The latest verified full-model result remains 573.333TPS.

Doubling FFN and dense alone would reach only724.6TPS.
Reaching1000 through those two buckets alone would require5.03× their
combined throughput if every other duration stayed fixed. Eliminating all
outside-kernel time alone saves only4.49%wall. Further launch-count cleanup
cannot be the main strategy.

The [shared/routed overlap audit](design/shared-routed-prefill-overlap-gate.md)
finds independent branches, but perfect hiding is bounded by the shared branch
(several percent globally) and requires proven concurrent owner lifetimes.
The [compact GU closure](evidence/compact-gu-opportunity-closure/README.md)
records why weight prefetch, expanded BF16, table layouts and simple occupancy
changes did not deliver large gains. A weight-address alias cuts requests95.6%
but improves matched timing only1.112×; bytes alone do not establish the limit.

The profiling question remains whether canonical compact GU is limited by mixed
instruction issue or unhidden operand delivery. The completed
[raw WMMA counter calibration](evidence/raw-wmma-cycle-calibration/README.md)
found approximately 1.044 work-counter units per issued WMMA. Its clock count
aggregates 20 WGP instances. This does **not** measure matrix-unit occupancy or
ready-wave starvation; the proposed work/clock ratio is therefore excluded.
No canonical GU counter pass was run using that invalid interpretation.
The next source/trace audits separate dense projection roles and examine the
retained canonical GU dependency traces before proposing another implementation.
The [larger-M/BK32/512-thread source audit](design/compact-gu-bm256-bk32-gate.md)
finds only a 5.5% reduction in VMEM instruction entries while source barriers
rise from 177 to 337 per wave. It is not yet justified as a large-gain prototype;
logical-byte reduction alone is insufficient. No credible measured2.011× implementation is established yet.

## Measurement control before the next performance claim

The [saved CPU attribution](evidence/profiler-cpu-attribution/README.md)
assigns 462.65 of 816.04 sampled CPU-seconds in the earlier 16K experiment to
profiler queue-interposition workers. It does not prove a throughput or power
penalty, but it exposes a material confound in the traced throughput baseline.
The [same-frozen-binary untraced control](evidence/four128k-untraced-control/README.md)
is now complete:571.497TPS/917.393s,14.95% higher throughput. All processes
exited0; hashes, fresh prompts and four2048-row formation match. Sparse sampled
CPU cores fall5.650 to0.945 and median GPU clock rises1.5225 to1.932GHz while
power mode stays balanced. This single comparison does not establish a causal
power mechanism. The old stage times are not rescaled as untraced measurements.

The [actual-weight HC Lt experiment](evidence/hc-f32-lt-integration/README.md)
is retained default-off: final complete-operation ratio1.033x with overlapping
windows, earlier1.08x. It is not in the measured binary and is not a robust8%
serving gain. The split-only HC dead-write optimization remains in a separate
worktree pending backend/capture/stager qualification. Neither is the main2x
strategy. Lightweight aggregate phase timing is being prepared so subsequent
macro-level measurements need no per-kernel tracing workers.

### Q_B / expert stream-overlap discriminator

The [completed paired control](evidence/qb-selector-gu-coexec/README.md)
measures 18.06833 ms serial versus 17.76746 ms concurrent for identical
work: one BF16 Q_B GEMM and four compact selector-GU calls. The 1.665%
elapsed reduction is too small to justify the production wavefront rewrite.
A separate short kernel/ROCTX/HIP trace proves real execution overlap:
15.17808 ms of GU intervals intersect Q_B. In that single instrumented
packet, Q_B expands from 6.36228 to 20.86252 ms; the four GU durations sum
to 13.39872 versus 15.17808 ms. All five concurrent launches have returned
within 0.146 ms of range start, so late host dispatch does not explain the
long completion. The actual Q_B symbol and resources match the frozen
reference. Numerical, poison, immutable-input and binary identity gates pass.

These observations close simple independent-stream hiding for this pair.
They do not identify the contested DDR/cache/LDS/issue resource or prove
that every integrated pipeline must fail. The short trace does not replace
the sustained unprofiled timing or change the verified 573.333 TPS model
result. No serving scheduler or kernel has been changed by this experiment.

### Production selector integration and new lightweight measurement

The [cached-selector decoder is now integrated in source](evidence/iq2-selector-production-integration/README.md)
for compact BIG GU with intermediate dimension2304/input dimension5120.
All258 previous production kernel instruction bodies remain unchanged;
other shapes and SMALL/native operations retain their original paths.
The new kernel matches the qualified candidate's6311 instructions apart
from24 table-symbol relocations and has no private storage or spills.
It adds6144 bytes of immutable module tables, with no workspace upload.

Production-backend baseline/candidate comparison matched all recorded
outputs and intermediates; two captured replays, ten guard cases, source
immutability and owner refunds passed. The maintained four-member stager
produced identical179138344-byte state with baseline, candidate, and
candidate plus [expanded lightweight timing](evidence/cohort-prepare-timing/README.md).
This qualifies execution, not a full-model throughput improvement.

The frozen four-by131072 fresh-token run completed at
`/home/llm-server/ds41-benchmarks/prefill1000/four128k-selector-prepare-timing-v1`.
It keeps the earlier configuration/environment, activation precision,
adaptive policy and power settings. The only environment difference is
the private library snapshot directory. Existing engine subphase timers
now cover actual cohort preparation, without new GPU synchronization or
SDK interception. The completed run measured569.632TPS; the previous best remains573.333TPS.
The1000TPS goal remains open; see the latest report at the top of this ledger.

### Compressed K256 LDS staging: tested and closed

The [compressed-block staging control](evidence/iq2-k256-compressed-lds-result/README.md)
passed full F32/BF16, independent decoded-reference, fresh post-timing poison
and immutable-input checks. Its source-alignment proof prevents invalid
16-byte casts. Compiler allocation improves253→219VGPR with no spills,
64512B LDS and no early pre-matrix raw-copy wait. Nevertheless, q128 takes
2.24735→2.39363ms (6.51% slower), and q3416.23113→6.60070ms (5.93% slower).
Both ABBA rounds lose. The change adds raw LDS traffic and roughly doubles
staging barriers; fewer global instructions and registers do not establish
shorter runtime. This candidate is closed without full-FFN integration,
profiling or tile variants. Production remains the qualified cached-selector
implementation; no additional server TPS gain follows from this test.

### Q2 down padding-free LDS: closed at compile gate

The [fixed XOR layout](evidence/q2-big-xor-lds-compile/README.md) was motivated
by captured operand waits and the compiler's six-wave LDS/register allocation
ceiling. CPU address/inverse checks pass and LDS falls36864→32768B, but actual
register use rises169→207, exceeding the192-register limit for eight waves.
Compiler occupancy is seven individual waves; whole256-thread workgroup
packing does not establish an increase beyond the original six. Paired weight
stores survive, but selects/addressing add66 static instructions. The required
resource gate fails, so no GPU test, production change or timing claim follows.
This closes this layout without a mask/register-clamp sweep.

### Current cached-scale GU instruction capture

The [exact production capture](evidence/current-gu-big-production-att/README.md)
qualifies the current code object, complete outputs/restore/owner refunds and
four complete working waves (5120 WMMA each), excluding982 complete sentinel
waves. Largest sampled four-wave matrix gaps occur at K64 stage frontiers;
within16, K16-boundary and K64-boundary median successful-issue gaps are
51,466.5 and3728.5 raw shader ticks respectively. These sampled sparse-grid
observations are not full-serving occupancy or global idle percentages.

The pre-overwrite VMEM/LGKM wait contributes only2 raw preissue-stall units
per hit:316 inter-stage hits/632 units, or320/640 including final retirement.
Therefore the large frontier gap cannot be attributed to an unnecessary
VMEM drain from that instruction alone. Rendezvous, decoder and LDS operand
delivery remain mixed. No deployable speedup or new TPS result follows.

### Canonical GU local-only barriers: measured and closed

A scoped control changed only the bootstrap and two K-loop barriers to HIP's
local-memory release/barrier/acquire; output/epilogue barriers stayed original.
The exact routed-wrapper baseline preserves all259 existing instruction bodies;
both arms retain253VGPR,55296B LDS, zero scratch/spills and identical WMMA
order/FLAT loads. Three static global cache invalidations disappear, while
local drains and real data dependencies remain.

Matched ABBA×2 whole-GU median window means: q1282.292879→2.283611ms
(1.00406×); q3415.906935→6.020864ms (0.98108×). Both cases exited normally
and passed full poisoned F32/BF16, independent CPU-decoded reference, FP64
spots, changed-block-scale and immutable-input checks before/after timing.
The predeclared1.2×-both-cases followup gate fails. No integration, full-model
run, extra profile or fence variants follow. Removing these unnecessary global
fence obligations does not deliver a material runtime gain in this control.
Original runner76087 is terminal; frozen receipts are in
`~/.cache/ds41-runs/iq2-routed-local-barrier-host-v2`. Production is unchanged.

### Independent dense Q_B filtered-read measurement

One model-free production-shaped BF16 Q_B operation (M32768,N2048,K1280;
F32 accumulation/BF16 output) ran eight ten-GEMM packets, with two-second
start spacing and quiet response windows. All67,108,864 output words,64FP64
spots and weight/input immutability checks pass; original38060 exited normally.
The low-range read-integral/background/recovery/sample-resolution gates pass.

The firmware-read estimate is145.621MB/GEMM, with observed-background/edge
range101.792–169.501MB. Mean event duration is7.171113ms/GEMM, yielding
20.307GB/s readmetric divided by active time (14.195–23.637GB/s range) and
23.957 useful TFLOP/s. The2.684GB logical tiled-read census is not external
DDR bytes. Writes are unmeasured, and spaced synthetic execution/cache/clocks
differ from serving; this does not replace the detailed server dense row or
prove total-memory bandwidth utilization. It does undermine a strategy based
solely on treating that logical-read census as saturated physical DDR.
Frozen raw samples/receipts: `~/.cache/ds41-runs/qb-sensor-integral-v1`.

### Routed GU GLOBAL versus FLAT raw loads: measured and closed

The [address-space control](evidence/iq2-routed-global-raw/README.md) changes
only guaranteed-global IQ2 raw pointers. All32 static raw FLAT loads become
same-width GLOBAL loads, three waits disappear, and every original barrier,
cache invalidate, matrix instruction and resource allocation remains unchanged.
All259 existing baseline bodies match; both arms use253VGPR/55296B LDS,
zero scratch/spills.

Whole-GU ABBA×2 median window means: q1282.303307→2.288231ms (1.00659×),
q3415.905245→5.861044ms (1.00754×). Paired round signs disagree. Full
pre/post poisoned F32/BF16, CPU decode/reference, FP64 spots, scale variation
and immutable-input/module checks pass; original91507 exited normally.
The1.2×-both-cases followup gate fails. No integration, full-model rerun or
extra profile follows. Generic-address participation in LGKM counters is not
a demonstrated material runtime bottleneck for this matched fixture.

### Decoded-register pipeline with smaller wave tile: measured and closed

The [WTM16/512-thread control](evidence/iq2-wtm16-regpipe/README.md) retains
BM128/BN128/K64 and ascending matrix arithmetic, halves per-wave accumulators,
and overlaps next decoded packets with intervening matrix groups. CPU maps and
independent review pass. Actual compile191VGPR/55296LDS/private0 permits an
eight-wave resource ceiling; exact emitted interleave is retained, all259
baseline bodies unchanged. Actual runtime residency is unmeasured. The design
also increases aggregate fragment LDS reads50%; epilogue iteration count falls.

Full-GU ABBA×2 median window means: q1282.298602→2.360906ms (0.97361×),
q3415.985086→6.020453ms (0.99413×). Both rounds lose in both cases. Full
pre/post F32/BF16, CPU-decoded references, FP64 spots, changing-scale and
immutable-input/module gates pass; original74068 exited normally. The intended
compiled schedule/resource improvement therefore does not establish faster
complete execution. This test does not independently attribute the loss to LDS
traffic, occupancy, decoder overlap or scheduling. No integration or additional
variant follows. Production and measured server TPS remain unchanged.

### Packed native decoder: explicit test-gate amendment

Before any new compile/GPU result, root amended the source-only closure. The
94-operation estimate is not a compiler result or lower bound. One fixed packed
implementation will use the existing small FFN fixture, with no model load,
subject to numerical/ownership/resource review. The actual complete-operation
gate is at least 1.20x on two representative native-heavy rosters, both paired
rounds agreeing; mixed full costs must be retained. There is no variant sweep
or production default change. This resolves performance empirically rather than
claiming a source count proves a slowdown.
