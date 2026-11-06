# DS41 group-two fused union: source/resource gate

No build/GPU/implementation. This costs a **custom online sparse-union algorithm**, not another Lt geometry or the already-rejected single-query fused schedule. Actual64K group2 mean tile-rounded union972.66 (per-file means901.89–1051.18) implies roughly61 key16 stages, versus40 for640 keys. Arithmetic amplification averages1.52×. Raw union129 and compressed identities/membership remain separate; invalid rows zero-load and score-mask -INF. Each query retains its original neighborhood and frontier.

## Concrete mapping and state

Process two queries×32heads/CTA, two CTAs per pair for all64heads. Each16-column WMMA tile is two queries×eight heads. Four such column groups cover64 columns, with four waves/group splitting D512 into128 dimensions:16waves,512threads. This reduces the QK cross-dimension reduction from the old16waves to4; it does not remove it. Within each output coordinate the eight K16 Q fragments are accumulated in ascending order, then four F32 partials are added. PV uses eight dimension16 fragments/wave (128dims). Each original head has one sink and one normalization state, replicated only where PV dimension ownership requires it.

|Persistent/scoped state per consumer thread|32-bit words|
|---|---:|
|Q fragments:8×16halves|64|
|F32 output:8×8accumulators|64|
|Current QK score tile|8|
|Next latent-KV packets:2uint4|8|
|Membership packet/flags|about2|
|Current K/P fragments, scoped|about8+8|
|Max/sum/rescale and pointers/indices|compiler-dependent, roughly12–30|

Nominal total is174–192 words before allocation granularity/liveness effects, not a compiler resource receipt. Two CTAs require physical register allocation≤192VGPR/thread:32waves/WGP →8waves/SIMD×192=1536. Above192, one CTA may remain legal, but the occupancy premise changes. Actual private/scratch must be zero; no register clamp or invented role-liveness assumption. FP32 score versus old F16 shortcut is charged.

LDS per CTA: key16×pitch520×2=16,640B; transposed value512×pitch24×2=24,576B; F32 score partials16waves×32lanes×8floats=16,384B; membership16×2=32B. Total57,632B before tiny alignment/state extras, under64KiB. Two allocations are below128KiB/WGP. A genuine **double-LDS KV ring does not fit**:2×41,216+16,384+32=98,848B. Use one LDS tile with register prefetch, as libstrix does; all QK/PV consumers retire it before overwrite. Barrier publication/convergence must be lexical/common to all CTA waves; no producer-only CTA barriers.

### DS41-specific advantage over literal libstrix port

Current `fattn-ds41-two-pass.cuh` passes the **same F16 latent KV** to QK and PV. A single uint4 global packet can populate both row-major K LDS and transposed V LDS, preserving bits. Literal libstrix fetches separate K and V packets. Sharing the raw packet halves that payload lifetime (16→8 words/thread), removes duplicate global requests and might make the≤192 budget feasible. It still requires eight scalar16-bit transpose stores per packet; no free vector transpose is assumed.

Ideal KV row requests for the pair become2head-halfCTAs×U, versus2queries×640×2passes=2560 in an ideal cache-free source model. At U≈973, reuse is only1.315×. Existing inter-CTA caches alter physical traffic; it is not a DDR saving claim. Persistent Q removes repeated query-fragment loads/global pack use if fused with the maintained F32 RoPE→F16 boundary, but integrating that owner/lifetime is separate.

## Why it differs from previous failures—and why it may still fail

Old production streaming fused in `fattn.cu:2203–2501` uses16waves splitting D, per-headgroup partial reduction and online rescale, with many cross-wave barriers and few head threads executing softmax. Parallel-softmax and local-fullscore controls were not profitable. This plan instead has4-way partial reduction,16query/head columns per group, per-lane score/softmax work, persistent Q, union reuse and one latent packet for both operands. It is not the old algorithm under a different pitch. Yet it performs52% extra dots, adds per-query union membership checks, retains128words Q+output and may lose occupancy. Neither external1.5× nor our failed Lt control establishes its throughput.

The existing optimized two-pass uses64heads×64keys QK tiles and64heads×64dims PV tiles with no cross-wave F32 score reduction; it has four independent accumulators/wave. The union candidate trades this cleaner matrix loop for online fusion and operand reuse. The two-pass prefetch controls already show that eliminating request waits alone does not create a large win. This plan requires a stronger matrix/data-reuse advantage, not another wait-only claim.

## Precision and ordering gate

Maintain F16 Q after the exact current F32 RoPE transform, F16 latent KV, **F32 score partials and output accumulation**, F16 probabilities, F32 sinks/normalization, final F32 inverse-RoPE output. Initialize online max/sum with the one per-head sink (max=sink, sum=1, output=0), then preserve every query's causal membership. Scaling uses current scalar1/sqrt512, not libstrix's hard-coded1/16.

**Online F16 probability rounding is a real policy difference:** rounding exp(score−tile/runningMax) before F32 output rescale is not identical to the current full-score globalMax→F16 probability boundary. No F16 partial-score shortcut is permitted, but F32 partials alone do not solve this difference. If the requirement is identical rounding location, one must retain global scores or recompute QK after globalMax is known; the latter makes matrix work about1.5×A of current QK+PV (roughly2.28× at observed A), undermining the premise. Root explicitly permits this online rounding/reduction reordering under numerical and, if promising, model-quality gates. It is not an activation-dtype change and is not rejected for lack of bitidentity. No second QK pass is proposed; the exact-rounding alternative is only a cost comparison. Full original-vs-candidate outputs, FP64 spots, sinks, masks/tails and no-RoPE cases are necessary before timings.

## Decision

Source allocation is **plausible but tight**, not unworkable:57.6KiB LDS and a nominal174–192VGPR budget, helped by shared latent packets. Earliest useful implementation gate would be one compile/resource/ISA probe with real F32 partials, exact membership and retained Q/O; no GPU until actual no-scratch and load/barrier ordering are verified. A2× QK/PV component target requires >23TF/s effective issued compute at the measured group2 amplification, plus lower overhead than separate passes; halving the whole stage is stricter. The existing library bound10.6TF/s and previous fused negatives mean **no credible2× promise**. Root must decide whether this materially distinct custom algorithm is worth that single resource gate. No new experiment was run for this design.
