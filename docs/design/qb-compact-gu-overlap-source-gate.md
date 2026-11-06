# Q_B plus compact GU: one conditional overlap discriminator

A single model-free coexecution control is justified before any serving wavefront implementation. This pair has not been found among the maintained overlap controls reviewed: Q_B+attention, complete FFN+attention and expert GU+down are different pairs. Their contention results are serious cautions, not measurements of Q_B+GU. Resource fit and a useful balanced-packet budget permit a discriminator; they do not predict a gain. No build or GPU run accompanies this gate.

## Actual kernels and necessary resource fit

The [Q_B rocBLAS ATT](../evidence/dense-qb-rocblas-att/README.md), dispatch1 only, is actual BF16 operands/output with F32 accumulation: M32768,N2048,K1280,171.799GFLOP. It uses128threads,51200B LDS, SDK256VGPR/128SGPR and no scratch. Instrumented6.234ms is not the sustained timing reference. The steady ordinary rocBLAS path and frozen symbol should be preserved, not silently replaced by CK or tuned into a different GEMM.

Canonical compact GU BM128/BN128/WTM32/WTN64 uses256threads,55296B LDS,253logicalVGPRs,46logicalSGPRs and no private storage. Under the retained gfx1151 allocation model, conservatively round both wave32 VGPR demands to264 normalized words. One GU group contributes two waves/SIMD and one Q_B group one wave/SIMD across four SIMD/WGP:

| Necessary mixed placement | Budget |
|---|---:|
| LDS |55296+51200=106496B <131072B/WGP|
| VGPR/SIMD |2×264+1×264=792 <1536|
| Threads/WGP |256+128=384|
| Waves/WGP |8+4=12, averaging3/SIMD|

Neither a second GU nor a second Q_B fits that same WGP's LDS concurrently. GU alone can admit two groups/four waves per SIMD; Q_B alone can admit two groups/two waves per SIMD. The mixed case is therefore a compromise of three waves/SIMD, not extra resident matrix hardware. Actual SGPR allocation, scheduling and mixed-kernel co-residency are not certified solely by this necessary fit; SDK SGPR counts are not the compiler's logical counts. No occupancy claim follows without measurement.

## Why this pair might differ, and why it might still lose

The warm GU trace shows recurring waits before K64 matrix bursts. Q_B has no IQ2 codec and can in principle issue its prefetched matrix work while GU performs selector/decode/publication instructions. That is different from overlapping GU with another expert decoder or a fused attention consumer with partial-score reductions and repeated global/LDS staging.

However, the Q_B ATT also waits at global-packet→LDS publication and LDS fragments before WMMA. The pair still shares VMEM issue/cache service, LDS delivery, scalar/vector issue, matrix execution, package power and thermal limits. Earlier GU+down measured substantial inflation despite genuine overlap. Low SMU-derived memory throughput does not establish free operand delivery or a DDR-independent opportunity. This is a hypothesis about **complementary temporal feed**, not independence of hardware resources.

One existing eight-expert q128 GU call has48.318GFLOP and a roughly2.4–2.7ms measured service class, depending on canonical/selector arm and run context. Four such calls plus one Q_B carry365.072GFLOP. At an explicitly hypothetical34TFLOP/s useful issue rate, their arithmetic time is10.737ms, versus a roughly19–20ms serial packet using9ms Q_B and four2.4–2.7ms GUs. The implied headroom exceeds a20% packet reduction, but the34TF/s raw-register diagnostic excludes actual operand delivery and is **not a physical roof or forecast**. Real serial timing must be measured in the same fixture; do not combine historical sample times into the result.

## Chronology: mathematical independence is not current API safety

The current `AdaptivePrefillCohortCoordinator::step` in `runtime/src/deepseek4/adaptive_prefill_stager.cpp:940–1028` prepares every member, executes one packed8192 FFN, finishes all members, then advances. No unused Q_B from that same prepared cohort can simply run concurrently with its FFN: the current cohort already required those projections before FFN input exists.

Independent adjacent tile/layer work is mathematically available. The [two-tile wavefront audit](prefill-two-tile-prepare-ffn-wavefront.md) derives `FFN A(L) || prepare B(L)` after A's KV/compressor publication; B's same-layer input comes from completed layerL-1 residuals, not A's FFN output. It also explains why current single boundary/cursor, mutable selection carrier and shared MAX arena forbid implementing this by calling the stager twice. Typed outstanding boundaries, immutable per-tile authority, disjoint buffers and true SUM admission are required. Engram/context chronology, cancellation and capture ownership remain intact.

A positive tiny kernel-pair result would therefore be evidence about hardware complementarity only. It would not authorize the multi-owner wavefront or show that all494.064s prepare can overlap386.477s FFN. Near-perfect phase hiding is only the ideal sum/max thought experiment; causal bubbles, non-Q_B prepare work and residual device interference remain.

## Minimal matched control, no new model data or kernel algorithm

Reuse the frozen Q_B operation from `bench/check_ck_wmma_dense.cpp:65–83` / the existing attention-dense control, and canonical arm0 from the qualified selector-codebook GU fixture. Keep one fixed Q_B and four serial q128 GU calls as the balanced packet. The GU matrix arithmetic, lookup representation, route maps, clamp and BF16 hidden boundary remain unchanged. Do not add another geometry or selector on/off sweep.

The existing standalone GU launcher uses the default stream; a private fixture must launch the **same canonical kernel** explicitly on a GU stream. Bind a dedicated hipBLAS handle to the Q_B stream with `hipblasSetStream`. Allocate the union of Q_B and GU weights, inputs, outputs, library workspace and reference owners before timing. Use varying real fixture BF16 input values in four separate GU output slices; do not let later calls overwrite an output still checked. Reuse the existing canonical IQ2 payload/independent CPU-expanded reference, not new model downloads or artificial weight aliases.

Compare exactly two schedules: all five operations serial, versus Q_B on one stream while the four GUs stay ordered on the other. Start both lanes from one event, record each completion and join both before the stop event or any readback/free. No device synchronization or allocation belongs inside the packet. Repeat sustained A/B/B/A windows of at least2seconds/arm after matched warmup, report complete-packet event and CPU wall timing, actual library symbol/resource identity and read-only telemetry. No concurrent profiling pass.

Before and after timing, poison and fully compare all four BF16 GU hidden outputs, original inputs/weights/maps/bounds/descriptors and Q_B output; retain independent FP64 Q_B spots and GU CPU decode/spot checks. Require finite/nonzero data and no missing route writes. Both schedules use identical arithmetic, so their output equality should be exact even though independent vendor-versus-CPU numerical checks permit normal accumulation differences. Preserve all owners until both lanes join and verify cleanup/refunds.

A result below1.2× complete-packet throughput, or overlapping/noisy windows without a material gain, should close this pair without a phase sweep. If it does materially win, only then consider a short separate trace to distinguish real interval overlap/co-residency from accidental serialization, followed by the already-specified full prepare+FFN owner/admission gate. A kernel-pair positive is not a serving speedup and does not justify a scheduler rewrite by itself.
