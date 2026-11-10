# Coupled critical-path budget for1000 fresh tokens/s

CPU-only arithmetic/source audit, no build or GPU work. **A generous2x dense+
conversion gain and2x expert-matrix gain do not close the gap with the remainder
unchanged.** Approximately3x both buckets barely reaches the target only in an
explicit, unvalidated attribution-transfer scenario; it is not an achieved or
demonstrated feasible sustained schedule.

## Keep the two measured clocks separate

Four fresh131072-token prompts mean524288 tokens and a524.288s target. The
qualified untraced569.632TPS baseline means920.397730s: **396.109730s/43.0368%**
must disappear, or1.75552x total speedup. This total requirement is unconditional.

The [fresh trace](../evidence/current-four128k-20261110/receipt.json) instead
measures1043.475909s/502.443799TPS. Its family attribution is nearly serial and
closes, but clocks, instrumentation and adaptive residency can affect families
differently. No family below is rescaled into an asserted untraced duration.

|Disjoint attribution bucket|Traced seconds|Traced wall weight|
|---|---:|---:|
|D: all dense matrices|255.978716|24.53135%|
|C: all conversions|63.524749|6.08780%|
|E: expert GU+down matrices|357.258740|34.23737%|
|R: everything else, unchanged|366.713705|35.14348%|

R includes attention119.111s, indexer/selection59.374s, HC/normalization66.385s,
copy/fill29.075s, routing/native preparation/combine32.377s, other RoPE/unknown
8.682s, and outside-union51.709s. These are already disjoint labels; do not add
prepare/packed phases or API wait durations to them.

Treating **all D+C** as one optimizable whole-operator bucket is deliberately
generous: conversions also belong to FFN/cache/other paths, and D includes34.865s
of true-F32 HC matrices, not just ordinary BF16 projections. Source precision
boundaries cannot be dropped to make every matrix eligible. E excludes routing,
activation conversions and combine; a measured complete-FFN gain cannot also be
multiplied into D/C/R without allocating its work to disjoint buckets first.

## Floors and required coupled factors

Let `a` accelerate D+C and `b` accelerate E, with R unchanged. The attribution
model is `T_trace(a,b)=319.503465/a+357.258740/b+366.713705` seconds.
Its normalized form is `q(a,b)=0.306191510/a+0.342373730/b+0.351434759`.

Two separate uses are shown below:

* Absolute traced accounting reaches524.288s only if `q<=0.502443799`.
* **Conditional untraced scenario:** IF the untraced weights equal the traced
  weights,1000TPS requires `q<=0.569632`, and hypothetical TPS is569.632/q.
  This is sensitivity analysis, not an untraced prediction or a new benchmark.

|D+C factor a|Required E factor b, conditional untraced weights|Required E factor b, absolute traced target|
|---:|---:|---:|
|1.5x|24.334x|Impossible even deleting E|
|2x|5.259x|Impossible even deleting E|
|3x|2.948x|6.995x|
|4x|2.417x|4.598x|
|6x|2.048x|3.425x|
|Infinite, deleting D+C|1.569x minimum|2.267x minimum|

Optimizing **only D+C**, even deleting both entirely, leaves723.972445 traced
seconds: above524.288s. Under the conditional weight transfer, the remaining
fraction is0.693808490 and the ceiling is821.022TPS. There is no unconditional
untraced family floor without measuring its family weights.

|Illustrative coupled scenario, R unchanged|Traced accounting seconds|Conditional untraced TPS|
|---|---:|---:|
|1.5x D+C and1.5x E|817.889|726.75|
|2x D+C and2x E|705.095|843.00|
|3x D+C and2x E|651.844|911.87|
|3x D+C and3x E|592.301|1003.54|
|4x D+C and2.5x E|589.493|1008.32|

At2x E, D+C needs6.513x in the conditional scenario. Even granting **free all
conversions**,2x dense compute plus2x E gives only882.77 conditional TPS; dense
compute would need5.218x with C free and E2x. Fusion alone does not delete GEMM
arithmetic: free C at unchanged D permits only1.248x on D+C.

Alternatively, after2x D+C and2x E the conditional model still requires another
10.6085% of original total time from R: **30.1864% of that remainder**. A broad
fusion claim must identify those real R operations; wave waits are not idle
work to subtract. Even3x both major buckets leaves almost no target margin for
imperfect coverage, transport, smaller shapes or slower remaining paths.

## What current evidence supports

* [ROCm7.14](../evidence/rocm714-all-bf16/README.md) wins about1.161x on output-B
  GEMM, but Q_B/shared-GU do not show material wins. Output-B is51.588s in this
  trace: its~13.9% duration reduction would save only~7.17s/0.69% of this traced
  wall IF it transferred. It is not a16% improvement to all dense matrices.
* [Q_B locality](../evidence/iree-qb-late-raster/README.md) gives1.320x versus the
  paired IREE baseline, but mapped7.696ms still loses to rocBLAS7.063ms. It is a
  proven locality mechanism, not an additional current-production family gain.
* The [actual warm graph/isolated GEMM measurements](../evidence/umc-calibrated-profile-v1/measurements.md)
  give Q_B9.642/7.442ms and output-B10.392/8.707ms. Deleting every non-GEMM cost
  in those matched fixtures would yield only~1.296x/~1.194x graph gain at fixed
  GEMM speed. That is not a universal graph ceiling or cross-clock comparison,
  but it anchors why transport fusion alone is insufficient for a3x bucket.
* [Adjacent real histograms](../evidence/adjacent-hist-ffn/README.md) give only2–9%
  complete routed-operator gains from larger cohorts and fail their gate.
  [Cooperative magnitude construction](../evidence/iq2-cooperative-magnitudes/README.md)
  passes all numerical checks but loses~6–7% whole GU. Earlier selector/Q2-scratch
  improvements already reside in this baseline and cannot be counted again.
* [Projection-edge source audit](../evidence/prepare-projection-attention-edge-gate/README.md)
  retains BF16 boundaries, Q_A→RMS→Q_B dependencies and distinct output-A/B
  matrices. Eliminating a store/reload is different from deleting dots or
  conversion arithmetic. Existing conversion totals are not all elidable by one
  dense chain. Calibrated warm DDR results do not supply a free bandwidth factor.

The semantic model's useful dots imply about18.43TF/s at1000TPS, **before** issued
padding, exact codecs, routing, activation, normalization and selection. This is
not the required issued WMMA rate. The retained~38TF/s raw-WMMA result is an
isolated achieved rate, not a measured full-server cap at the trace's1.512GHz
median/~54W context. No50TF/s assumption or multiplication of local kernel rates
proves this engine schedule feasible.

## Decisive missing measurements

1. Untraced same-build family/phase attribution at the maintained power policy,
   with numerical/adaptive residency identity and sufficiently low overhead to
   quantify its perturbation. This validates or rejects the weight transfer;
   repeated full traced runs are not a substitute for that missing coupling.
2. **Whole eligible dense chains:** current F32-input/weight decode and casts,
   candidate GEMM, exact BF16 boundary, required consumers/transport, all shapes
   and actual role coverage. Attribute the specific conversions/copies removed;
   measure any R work deleted separately. Resident-BF16 GEMM speed alone cannot
   qualify dense fusion. Keep true-F32 and nonlinear boundaries intact.
3. Complete mixed-FFN improvement across maintained histograms/formats/short
   tails, including packing/native preparation/activation/down/combine and live
   owners. Establish its disjoint E/C/R savings rather than borrowing a BIG-GU
   factor. Any claimed multi-family schedule needs paired complete-cost timing
   and then fresh four-stream validation, not added standalone speedups.

No measured present combination closes the gap. The required coupled factors
explain the scale of missing work; they do not justify a random kernel campaign
or relaxing unchanged precision, power or adaptive best-loaded expert policy.
