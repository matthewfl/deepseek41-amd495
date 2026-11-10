# Coupled critical-path budget for 1000 fresh tokens/s

CPU-only arithmetic/source audit, no build or GPU work. **A generous 2× dense +
conversion gain and 2× expert-matrix gain do not close the gap with the remainder
unchanged.** Approximately 3× both buckets barely reaches the target only in an
explicit, unvalidated attribution-transfer scenario; it is not an achieved or
demonstrated feasible sustained schedule.

## Keep the two measured clocks separate

Four fresh 131072-token prompts mean 524288 tokens and a 524.288 s target. The
qualified untraced 569.632 TPS baseline means 920.397730 s: **396.109730 s / 43.0368%**
must disappear, or 1.75552× total speedup. This total requirement is unconditional.

The [fresh trace](../evidence/current-four128k-20261110/receipt.json) instead
measures 1043.475909 s / 502.443799 TPS. Its family attribution is nearly serial and
closes, but clocks, instrumentation and adaptive residency can affect families
differently. No family below is rescaled into an asserted untraced duration.

|Disjoint attribution bucket|Traced seconds|Traced wall weight|
|---|---:|---:|
|D: all dense matrices|255.978716|24.53135%|
|C: all conversions|63.524749|6.08780%|
|E: expert GU + down matrices|357.258740|34.23737%|
|R: everything else, unchanged|366.713705|35.14348%|

R includes attention 119.111 s, indexer/selection 59.374 s, HC/normalization 66.385 s,
copy/fill 29.075 s, routing/native preparation/combine 32.377 s, other RoPE/unknown
8.682 s, and outside-union 51.709 s. These are already disjoint labels; do not add
prepare/packed phases or API wait durations to them.

Treating **all D+C** as one optimizable whole-operator bucket is deliberately
generous: conversions also belong to FFN/cache/other paths, and D includes 34.865 s
of true-F32 HC matrices, not just ordinary BF16 projections. Source precision
boundaries cannot be dropped to make every matrix eligible. E excludes routing,
activation conversions and combine; a measured complete-FFN gain cannot also be
multiplied into D/C/R without allocating its work to disjoint buckets first.

## Floors and required coupled factors

Let `a` accelerate D+C and `b` accelerate E, with R unchanged. The attribution
model is `T_trace(a,b)=319.503465/a+357.258740/b+366.713705` seconds.
Its normalized form is `q(a,b)=0.306191510/a+0.342373730/b+0.351434759`.

Two separate uses are shown below:

* Absolute traced accounting reaches 524.288 s only if `q<=0.502443799`.
* **Conditional untraced scenario:** IF the untraced weights equal the traced
  weights, 1000 TPS requires `q<=0.569632`, and hypothetical TPS is 569.632/q.
  This is sensitivity analysis, not an untraced prediction or a new benchmark.

|D+C factor a|Required E factor b, conditional untraced weights|Required E factor b, absolute traced target|
|---:|---:|---:|
|1.5×|24.334×|Impossible even deleting E|
|2×|5.259×|Impossible even deleting E|
|3×|2.948×|6.995×|
|4×|2.417×|4.598×|
|6×|2.048×|3.425×|
|Infinite, deleting D+C|1.569× minimum|2.267× minimum|

Optimizing **only D+C**, even deleting both entirely, leaves 723.972445 traced
seconds: above 524.288 s. Under the conditional weight transfer, the remaining
fraction is 0.693808490 and the ceiling is 821.022 TPS. There is no unconditional
untraced family floor without measuring its family weights.

|Illustrative coupled scenario, R unchanged|Traced accounting seconds|Conditional untraced TPS|
|---|---:|---:|
|1.5× D+C and 1.5× E|817.889|726.75|
|2× D+C and 2× E|705.095|843.00|
|3× D+C and 2× E|651.844|911.87|
|3× D+C and 3× E|592.301|1003.54|
|4× D+C and 2.5× E|589.493|1008.32|

At 2× E, D+C needs 6.513× in the conditional scenario. Even granting **free all
conversions**, 2× dense compute plus 2× E gives only 882.77 conditional TPS; dense
compute would need 5.218× with C free and E 2×. Fusion alone does not delete GEMM
arithmetic: free C at unchanged D permits only 1.248× on D+C.

Alternatively, after 2× D+C and 2× E the conditional model still requires another
10.6085% of original total time from R: **30.1864% of that remainder**. A broad
fusion claim must identify those real R operations; wave waits are not idle
work to subtract. Even 3× both major buckets leaves almost no target margin for
imperfect coverage, transport, smaller shapes or slower remaining paths.

## What current evidence supports

* [ROCm 7.14](../evidence/rocm714-all-bf16/README.md) wins about 1.161× on output-B
  GEMM, but Q_B/shared-GU do not show material wins. Output-B is 51.588 s in this
  trace: its ~13.9% duration reduction would save only ~7.17 s / 0.69% of this traced
  wall IF it transferred. It is not a 16% improvement to all dense matrices.
* [Q_B locality](../evidence/iree-qb-late-raster/README.md) gives 1.320× versus the
  paired IREE baseline, but mapped 7.696 ms still loses to rocBLAS 7.063 ms. It is a
  proven locality mechanism, not an additional current-production family gain.
* The [actual warm graph/isolated GEMM measurements](../evidence/umc-calibrated-profile-v1/measurements.md)
  give Q_B 9.642 / 7.442 ms and output-B 10.392 / 8.707 ms. Deleting every non-GEMM cost
  in those matched fixtures would yield only ~1.296× / ~1.194× graph gain at fixed
  GEMM speed. That is not a universal graph ceiling or cross-clock comparison,
  but it anchors why transport fusion alone is insufficient for a 3× bucket.
* [Adjacent real histograms](../evidence/adjacent-hist-ffn/README.md) give only 2–9%
  complete routed-operator gains from larger cohorts and fail their gate.
  [Cooperative magnitude construction](../evidence/iq2-cooperative-magnitudes/README.md)
  passes all numerical checks but loses ~6–7% whole GU. Earlier selector/Q2-scratch
  improvements already reside in this baseline and cannot be counted again.
* [Projection-edge source audit](../evidence/prepare-projection-attention-edge-gate/README.md)
  retains BF16 boundaries, Q_A→RMS→Q_B dependencies and distinct output-A/B
  matrices. Eliminating a store/reload is different from deleting dots or
  conversion arithmetic. Existing conversion totals are not all elidable by one
  dense chain. Calibrated warm DDR results do not supply a free bandwidth factor.

The semantic model's useful dots imply about 18.43 TF/s at 1000 TPS, **before** issued
padding, exact codecs, routing, activation, normalization and selection. This is
not the required issued WMMA rate. The retained ~38 TF/s raw-WMMA result is an
isolated achieved rate, not a measured full-server cap at the trace's 1.512 GHz
median / ~54 W context. No 50 TF/s assumption or multiplication of local kernel rates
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
