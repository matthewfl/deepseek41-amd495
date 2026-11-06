# Model-free complete HC boundary fusion control

No serving transaction change. One2048-row geometry, D5120, fourF32 HC planes. Baseline post/collapse/RMS/split kernels are extracted verbatim from current source; source hashes and generator retained. Both arms run the SAME trueF32 `hipblasSgemm(opT,opN,M24,N2048,K20480)` and same Sinkhorn/split kernel. No BF16/F16/FP8 shortcut or GEMM precision change. Required canonicalR, collapsed vector and normalizedR writes are included in BOTH arms.

## Actual qualification and timing

Final build95839 terminal0; pre-GPU resource checks precede GDB16739 terminal0/normalexit under exclusiveflock. Candidate43VGPR/21SGPR/128B LDS/0private/0spills. Actual native device owners have128B head/tail canaries, all checked; inputs random nonzero, normalized/mix/split signal checked. No serving-memory admission claim follows from this standalone allocation.

|Full output|Elements|Bit mismatches|maxabs|NMSE|
|---|---:|---:|---:|---:|
|CanonicalR|41943040|0|0|0|
|Collapse|10485760|0|0|0|
|NormalizedR|41943040|342756|4.76837158e-7|7.52909029e-17|
|F32mix|49152|418|4.47034836e-7|4.16017936e-15|
|Split|49152|266|1.78813934e-7|5.77421658e-17|

Initial strict failures are preserved. A missing scoped contraction-off collapse plus HIP RN-add wrappers initially allowed FMA: using the ORIGINAL bare addition tree under contraction-off fixes FULL collapse equality. NormalizedR remains tiny-different despite changing candidate divisor/epsilon to runtime arguments matching baseline. Candidate computes the same intended F32 sum-of-squares/reduction/rsqrt/scale with post values retained in registers, whereas baseline reloads materializedF32. Their optimized scalar/reduction lowering is not proven instruction-identical; do not attribute the remaining difference solely to constant divisor or claim strict bit identity. No further flags/geometry variants were tried. Parent authorized bounded numeric qualification: finite, fullNMSE<=1e-12,maxabs<=2e-5 (canonical/collapse still EXACT). Actual downstream errors are far below these bounds. All relative quantiles are in gdb.log/receipt. Four independent FP64norm rows81920elements give baselineNMSE9.65e-16 versus candidate1.94e-15: both retain fullF32 quality scale, but model/sequence quality remains unqualified.

Warm matched wholepipeline ABBA,11repetitions/window (all readbacks/oracles outside timing):

|Arm|Window1 ms|Window2 ms|Median ms|
|---|---:|---:|---:|
|Reference post+collapse+RMS+F32SGEMM+split|7.121465|7.118767|7.120116|
|Fused producer+SAME F32SGEMM+split|5.764749|5.778337|5.771543|

Wholepipeline1.233659×,18.9403% shorter, saving1.348573ms per2048-row boundary. This measures the COMPLETE pipeline including coefficient arithmetic and required writes, not only the fused kernel. A purely conditional10440equal-boundary scaling gives14.079s; serving tails/placement/ownership differ, so this is not a forecast. Do not subtract19% from the whole47s class or claim47s removable. Prior fullHC coefficient+boundary envelope is~75–95s including unrelatednorms: this conditional~14s is modest and cannot close1000TPS alone.

## Concrete integration design for review — no code yet

A raw PendingPost crossing yields would retain oldR, FFNblockout and split plus graph arenas, postpone canonical publication and complicate cancel/import semantics. Retaining normalizedR for4members costs671MB and is NOT recommended.

Prefer **eager next-HC-pre completion within the existing boundary lifetime**, with a typed small memo:

1. For attentionpost→FFNpre, both phases already execute within one member's prepare call. Build fused post/collapse/RMS followed by the unchangedF32fn GEMM and split in one physical graph lifetime. Produce canonicalR, collapsed FFN input and next split directly into their existing admitted boundary owners. No yield between producer/consumer, no extra normalized owner retained.
2. For FFNpost→nextlayerATTNpre, complete the same next-HC-pre pipeline BEFORE finishing/yielding the member. The next layer's immutablefn/base weights are known. Retain only a typed `PreparedHcPrelude` (collapsed5120-vector plus split24), not normalized20480-vector. Reuse the member's existing collapsed/split boundary slots only AFTER their current packedFFN/capture/HCpost readers finish. Four collapsed/split slots already exist; no671MB newnorm cache is required. The temporary normalizedR is normal same-phase GEMM input and dies before yield.
3. Next prepare consumes that memo once, bypassing only the now-completed HCpre work. Bind memo to request hash/member/cache, canonicalR owner+generation, exact absolute row interval/strides, next layer/ATTNvsFFN and immutable HCweights identity. Validate against the canonicalR owner and generation, not an expert precision epoch. Later background expert upgrades do not invalidate already-computed numeric state, and no per-sequence expert precision record is introduced. Do not reuse solely by pointer/shape. Expert leases remain until their producer GPU reads finish, as now; numeric memo does not authorize stale descriptor publication.
4. Existing causal cone can clip the next layer to a suffix: memo must expose a canonical-offset view, never renumber WMMA/query coordinates. Skip precompute when next layer has no query work or is onlyKV and does not consumeHCpre; handle last layer/head separately. A cache restore/import, modifiedR, cancellation, exception or member retirement invalidates memo; canonicalR must already be complete, so no hidden pending state is exposed to external consumers. Decode/quality work cannot borrow/overwrite its owner while stager lease lives.

This is a design to review, NOT implementation-ready transaction code. The key proof still needed is alias/lifetime compatibility of existing member boundary slots and actualphase peak when the temporary normalizedR coexists with post inputs. If existing slots cannot safely be reused, admit and measure the extra42MB/member explicitly rather than silently retaining671MBnorm or changing memory policy. Never rerun attention/FFN to rebuild the memo. Full optimized graph owners, cancel/import/epoch and clipped-row tests precede model integration/quality/performance qualification.

## Reproduction/provenance

`build.sh` uses sharedflock/180s and gfx1151clang22, no more than a single compiler invocation. `generate_reference.py` records actual source hashes; `reference.cuh` retains the exact extraction. Runtime command was sharedflock +timeout90s GDB batch; no fullmodel. `receipt.json` pins executable/codeobject/ISA/source and timings; finalresources/logs/ldd retained. ISA at `/home/llm-server/.cache/ds41-runs/hc-boundary-control/isa.txt` with hash in receipt. No further kernel variants authorized by this receipt.
