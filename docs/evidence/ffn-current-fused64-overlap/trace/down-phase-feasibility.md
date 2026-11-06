# Source-only before-down overlap feasibility

No new build, GPU run, kernel, or serving edit was made for this assessment.

The exact full-FFN host producer is `runtime/deps/llama.cpp/ggml/src/ggml-cuda/mmb-ds41-bulk.cuh`: after `ds41_bulk_native_hidden` and before the first Q2 `mmb_routed_kernel` launch (lines222–225 in frozen bfbfe642). Every compact/native GU and the shared branch has already been enqueued on the FFN stream. Recording a precreated HIP event here and making the independent attention stream wait on it would preserve all FFN launches, tensors, format tables, journal consumers, and graph outputs. The existing whole-FFN graph must remain intact.

There is currently **no public host callback/event seam** at that point. `bench/actual_sorted_ffn.inc` has separate GU/down lambdas, but is compact-only, supplies zero shared output, and changes hidden layout: it cannot substitute for this complete mixed-FFN control. The smallest honest implementation would be a private, scoped diagnostic event hook in the actual bulk host producer, compiled into one private MMB TU, with the normal path untouched. This requires explicit approval; no interposer or replacement raw FFN wrapper is proposed. Event ownership must survive completion of both streams; eager replay and generic capture remain disabled as in the qualified fixture.

## Why one control is justified, but not predicted to win

For49152routes, D5120, H2304, useful down work is1.159641TFLOP versus2.319282TFLOP for paired GU (two projections). Down uses one weight projection and writes routed F32 output (1,006,632,960bytes) rather than one BF16 hidden plane (226,492,416bytes); these are logical full-plane extents, not measured memory traffic. Compact encoded down weight bytes per expert are84/256 times D*H versus two GU projections at66/256 each: down/GU encoded payload ratio0.63636. Down therefore has less matrix work, a different codec, and a larger output store boundary. It is still a WMMA/DDR/LDS consumer, not a demonstrated complementary engine.

Source-declared BIG compact LDS is36,864B for down versus55,296B for paired GU; adding fused64's57,632B gives94,496B versus112,928B. Both fit the128KiB WGP bound. This is capacity arithmetic only; register allocation and actual scheduling still matter. The current trace contains **zero attention overlap with either down family**, so its unchanged down timings do not establish complementarity.

In the instrumented serial four-attention packet, compact+native down take94.703618ms, plus11.687259ms combine and0.324140ms capture. Attention takes87.184217ms. Thus the remaining suffix is long enough to make a delayed-start discriminator meaningful, while its conditional ideal hiding ceiling is the smaller packet/suffix duration—not the entire FFN. These profiler numbers are not an unprofiled performance forecast.

## One proposed diagnostic, pending authorization

Reuse the exact qualified complete-FFN/four-distinct-fused64 fixture and its two contexts, one provider/bank, full finite/bitwise source/output/journal checks,128FP64attention spots, blocking-wait policy, and physical lifetime accounting. Add one precreated before-down event; serial arm retains full-FFN→attention ordering, candidate attention waits on the down event. Measure the **entire packet from before all FFN work to both streams complete**, including the untouched router/shared/GU prefix and all combine/capture work. Keep four ABBA windows, no stage-only headline, no priority/tile/format sweep. A separate small trace should confirm event ordering and actual down overlap only if the whole-packet control warrants it. This tests a necessary scheduling mechanism, not full-PREP overlap or production wavefront feasibility.
