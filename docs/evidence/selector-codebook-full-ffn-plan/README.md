# Complete mixed-FFN selector-codebook control: prepared, not built

The [qualified isolated GU result](../iq2-selector-codebook-gu/README.md) justifies testing the complete operator. This plan changes only compact IQ2 BIG GU BM128/BN128/WTM32/WTN64. All compact SMALL, native GU/hidden conversion, compact/native down, normalization, router, shared expert, combine and journal operations remain the frozen baseline. No production source, model checkpoint, precision policy or GPU state is changed by preparation.

## Why the isolated export cannot be called directly

The isolated `ds41_selector_codebook_launch` accepts contiguous gate/up payloads with `expert_bytes`, lacks the production format/pointer checks, and launches on the default stream. Mixed FFN uses individually admitted expert pointers and the backend stream. Calling that export unchanged would access the wrong experts and break ordering.

The private complete-operator TU therefore reuses the **already-qualified selector helper and6144-byte immutable codebooks**, but mechanically copies the frozen production BIG wrapper. The new wrapper retains descriptor sentinels, expert format16 checks, individual gate/up pointers, missing-pointer handling, partial channel/route bounds and original scatter; it changes only `mmb_tile_gemm_glu` to the selector helper. Host dispatch passes the same backend stream. A private thread-local0/1 switch selects original/candidate at the single compact BIG launch. There are no child streams, new model-policy flags or alternate geometry.

The positive q341 microtest already qualifies the selector helper's partial route tile in isolation. Complete FFN must still compare its real generated descriptor distribution; that prior test does not make full-operator validation optional.

## Frozen inputs and dependencies

`bench/prepare_selector_codebook_ffn.py` generates source/commands only; it has no build or GPU option. It pins the existing `ffn-expert-parity-v1/plan.json`, source worktree `~/ds41-ffn-parity-base` at `bfbfe6421bc57c90a27349ad46dbfbac5ebad7ad`, existing compile commands and unchanged backend link objects by hashes. It verifies the qualified selector codebook hash and records the extracted helper/wrapper and generated source hashes.

The inherited `bench/check_ffn_fused64_overlap.cpp` graph/weight classes and `bench/ffn_expert_parity_main.inc` supply the complete four2048-member/8192-row graph, D5120/I2304/E384/top6,336 compact/48 native expert formats. Inputs/compact/shared/router data are deterministic fixture data and native experts use the existing official extracted payload directory `~/.cache/ds41-runs/prefill-native-big-payloads`. These are controlled learned-router counts, not newly captured production activations or model-quality evidence. The script neither downloads nor creates expanded model weights.

The isolated runtime directory copies hash-checked `libggml.so.0`, `libggml-base.so.0` and `libggml-cpu.so.0` from `~/ds41-benchmarks/prefill1000/four128k-unprofiled-frozen-v1/runtime`. Its private `libggml-hip.so.0` would replace only `mmb.cu.o` in the pinned backend link recipe. All other object hashes are checked. Host linkage retains hash-checked copies of `libluce_common.a`, `libpthread.a`, `libds41_quantization.a`, `libds41_roctx.a` and `libds41_checkpoint.a` in the existing parity artifact; original hashes are retained in the plan. `LD_LIBRARY_PATH` points at the new private runtime before `/opt/rocm/lib`. No mutable production DSO is overwritten.

Generated artifact: `~/.cache/ds41-runs/selector-codebook-ffn-v1/`. The [plan](plan.json) contains exact compile/link commands and pinned paths. Preparation completed with CPU-only hash/source assertions. No build or GPU execution has occurred.

## Required gates before timing

After separate authorization, compile the one private MMB TU and small host fixture serially under the shared GPU/build flock, using the commands' recorded working directory and at most32 compiler threads. Inspect candidate BIG resources/native matrix instructions and zero scratch; its production-wrapper resource class must be requalified even though the standalone wrapper passed. Check unchanged SMALL/native/down kernels against the paired baseline rather than assuming full-TU compilation cannot alter them. Resolve all GGML libraries to the private directory before execution.

The inherited fixture preserves these checks:

- Initial poisoned hidden/routed buffers; full canonical versus candidate BF16 hidden, F32 routed intermediates, route source/destination IDs, bounds and both descriptor arrays.
- Full final producer/member outputs, shared output, normalized inputs, routing/IDs, per-member journals and completion tensors, with finite/nonzero reference checks.
- Journal request hashes, positions, row counters and mixed native/compact counts.
- Source tensors and all expert/shared/router payloads immutable, before/after the timed region.
- Same graph-owned workspace, same snapshot lease and provider/bank; context teardown, pool trim and all physical-ticket refunds.

The candidate is rerun with poisoned outputs after timing before the final full comparison, rather than accidentally validating only a final baseline call. Comparison is bitwise here because this decoder replacement preserves all original arithmetic; numerical reassociation is not the candidate mechanism.

**Capture limitation:** the inherited complete-FFN fixture explicitly disables generic capture and owned replay. This preparation does not claim capture/replay/cancellation qualification. A positive complete-operator result would still need the maintained stager's capture/cache/journal/cancellation/restart tests before serving integration. No omitted capture gate is labelled passed.

## Complete-operation timing and decision

Only modes0/1 exist: complete original FFN and complete FFN with selector BIG GU. Warm both arms, then run sustained A/B/B/A windows, each at least2000ms of accumulated GPU work and at least three full graph executions. HIP event and CPU wall times cover the whole graph. Grouping, input conversions, shared expert, native work, hidden conversion, down and combine stay inside both timing intervals. CPU validation, setup, allocation and model-free data preparation are outside and documented. No timing claim follows from this source preparation.

No expanded owner or per-expert repack is introduced; only6144 bytes of immutable codebooks and the private diagnostic kernel/control metadata are added. The existing fixture owns reference snapshots and its admitted model-free weights. Report its measured physical peak/refunds; do not call the diagnostic peak a production capacity proof.

After the resource gate, the plan's GDB command must run under exclusive `~/.cache/ds41-gpu.lock`, a bounded600-second process-tree deadline and the pinned environment. Preserve return-child-result, stdout and explicit normal exit. The final result must compare complete-operation windows and explain any resource or unchanged-kernel differences. If whole FFN does not materially improve, retain the isolated positive without promoting this private path or starting a geometry sweep.

Reproduce source preparation only:

```
python3 bench/prepare_selector_codebook_ffn.py
```

## Compile-only gate completed

One authorized build completed under the shared lock: HIP47.525s, DSO link0.115s, host24.395s and host link0.064s, all exit0. The generator now sends the host map to the **new** artifact and explicitly retains the frozen bulk-header include; the original source-only plan is superseded by the updated command record without changing the prior parity artifact. Candidate and original BIG both report253VGPR/46SGPR/55296B LDS/private0/spills0. All141 shared original routed GU/down/native/input/combine functions have identical compiler assembly after normalizing only per-function LLVM BB/constant-pool ordinal labels; registers, instructions, control and symbolic constant operands are preserved. Both private control exports are visible, and all four GGML DSOs resolve to the private artifact. See compile-gate and unchanged-kernel receipts. No GPU execution is claimed by this compile gate.

## ONE complete-FFN run: normal exit, modest positive

Authorized run85634 exits0 normally under GDB after13.218s, without retry or profiling. Shared lock is released. All full hidden/routed/metadata/output/journal comparisons, poisoned candidate rerun after timing, input/weight immutability and physical refunds pass. The graph contains78 nodes and all three shared GEMMs. Controlled learned routing has9425 native routes of49152, with336compact/48native formats. Graph buffer3,122,857,088B and bulk scratch1,627,790,896B are unchanged; peak booked11,166,674,944B includes the diagnostic owners, not a production admission claim.

| Sustained complete8192-row FFN window | GPU ms/call | CPU wall ms/call | GPU window ms |
|---|---:|---:|---:|
| A original |279.832|280.356|2238.654|
| B selector BIG |271.865|272.334|2174.920|
| B selector BIG |263.869|264.314|2110.949|
| A original |276.554|276.961|2212.431|

Pooled two-window means are278.193→267.867ms, **1.03855×** or3.712% less complete-operation time in this run. Both candidate windows are faster than both original windows, but only two windows/arm were measured and clock drift is substantial: approximate raw gfxclock means rise1798.8→1902.0→1998.5→2062.9. The candidate itself changes by3.0% between windows. Do not normalize timing using those filtered samples, infer a confidence interval, or advertise3.7% serving improvement.

The [path audit](run-v1/path-audit.json) checks the emitted host setter writes the same TLS slot read by the bulk dispatcher; its nonzero branch selects the candidate BIG stub. Capture/replay is disabled and backend dispatch remains on the caller thread, so mode1 selects this path rather than an old captured launch. This is a source/emitted-host-code audit, not a profiled GPU dispatch census. No additional profiling pass was launched.

This result supports continuing the existing serving-qualification decision with a modest operator gain; it is not the main1000TPS mechanism. Capture/cache/cancellation/restart/stager checks remain open before production integration. Raw stdout, telemetry, immutable pins and analysis are retained in `run-v1/`. Reproduce the CPU analysis with `bench/analyze_selector_codebook_ffn.py ARTIFACT/run-v1 --output FILE`.
