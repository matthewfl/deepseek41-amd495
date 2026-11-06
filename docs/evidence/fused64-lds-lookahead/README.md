# Current fused64 LDS-fragment lookahead: one bounded control

Plan before compilation: preserve the current 512-thread, 64-head, 16-key stage geometry, all arithmetic order/rounding, selected-row addressing, raw/compressed masks and all CTA barriers. Current source loads one K/V fragment immediately before its consuming WMMA. This control keeps a rolling current/next fragment, issues the next LDS load before current WMMA, and retains compiler scheduling fences. No global-prefetch, ID-hoist, padding, geometry or union change.

Pre-GPU gates: emitted current-production consumer must show next-fragment LDS issue before independent current WMMA, <=192 logical VGPR, unchanged 57632-byte LDS and zero private/scratch/spills. Stop on any gate failure; no register/tile/fence variants. If gates pass, use existing complete 2048 operator output/FP64/partial-selection/owned capture-replay tests and matched ABBA full-operation timing. Shared GPU/build flock and bounded processes, <=32 compilation threads. No full model or power changes. Keep baseline library and original source frozen.

## Closed at compile gate

The one private fattn compile and link exited0 under shared flock, timeout240s, MAX_JOBS/CMAKE_BUILD_PARALLEL_LEVEL32; observed compiler process had one thread. No GPU/backend initialization or performance run occurred. Actual device ELF bytes occur verbatim in the linked private DSO at offset12308480; resources and final encoded ISA refer to that ELF.

The intended next-fragment movement is emitted in BOTH QK and PV: two 8-VGPR fragment banks alternate, and seven `lgkmcnt(2)` waits per phase leave the next two b128 loads outstanding over current WMMA. QK example: next-fragment bank v[180:187] is loaded before WMMA0 at0x49458; WMMA1 at0x49474 consumes that bank. A later load at0x49460/0x49468 is consumed by WMMA2 at0x49490, crossing intervening WMMA1. PV alternates v[181:188]/v[189:196]; loads0x49bf4/0x49bfc are consumed by WMMA10 at0x49c24, crossing WMMA9 at0x49c08. Each phase ends with lgkmcnt(0), as required for the final fragment. Sixteen static WMMA and original CTA barriers remain.

**Resource gate fails: 197 logical VGPR, 57632B LDS, private0/ScratchSize0.** The predeclared maximum was192. Production reference is188 logical VGPR. A 16-half fragment occupies eight VGPR; the design now retains current AND next fragment instead of one. Final ISA exposes the two disjoint banks above, directly establishing the extra eight-word operand lifetime. Net compiler allocation grows nine VGPR, not exactly eight: overall register numbering/allocation shifts as well, so do not assign the ninth to an unverified semantic temporary. This is a dependency-overlap/resource tradeoff, not failure to emit the intended schedule or a measured runtime regression. Compiler reports seven individual waves versus the <=192 eight-wave resource hypothesis; actual runtime residency was not measured.

Per plan, stop without numerical/full-operator/capture/GPU tests. No register clamp, phase-only variant, geometry/fence sweep, integration, performance or TPS claim follows. The source is retained only in this private worktree; normal serving remains unchanged. Frozen artifacts: `~/.cache/ds41-runs/fused64-lds-lookahead-v1`. Offline analyzer `bench/analyze_fused64_lds_lookahead.py` regenerates resource/ISA count/embed/hash receipt. `bench/build_fused64_lds_lookahead.py` is the saved-temp private build helper; caller must hold shared flock.

# Reproduction scope

The rejected implementation is retained in `candidate.patch` and its isolated
worktree commit, not enabled in the production attention source. Reproduction
requires applying that patch in an isolated checkout before the pinned build;
the production implementation remains unchanged.


## Resource-gate revalidation: API occupancy is unchanged

Root subsequently authorized ONE bounded module attribute/occupancy query, not a kernel benchmark. Source `bench/query_fused64_lds_occupancy.cpp` contains no launch calls. It compiled and executed once under shared flock/timeout60s, loading the actual captured production ELF and the compiled candidate ELF. Both module queries return normally. Runtime70253211 reports188 versus197 registers, max512threads,57632B static shared and0local bytes for both. At blocksize512/dynamicshared0, `hipModuleOccupancyMaxActiveBlocksPerMultiprocessor` returns **1 for BOTH**.

Device API reports20multiprocessors,32-lane waves,2048maxthreads/MP,65536B shared/MP and shared/block,196608registers/MP. This API domain is not safely relabeled physicalCU: hardware is commonly described as40CUs/20WGPs, while reported LDS capacity is64KiB rather than the128KiB/WGP source model. The query is a runtime resource-model result, not achieved residency or a physical one-CTA/WGP measurement.

Therefore the earlier192-register threshold must remain recorded as a FAILED PREDECLARED HYPOTHESIS, not proof of an actual occupancy loss. The two-CTA register arithmetic changes potential8→7waves/SIMD, but the runtime API already admits only one512-thread group for the baseline. No API occupancy reduction is observed for197. With private0, unchangedLDS and proven emitted lookahead, recommend root explicitly amend the gate BEFORE timing and authorize one existing complete-operator baseline/candidate comparison. No numerical or performance qualification, gate waiver by elapsed time, or additional source variant follows from this query. Initial compile-only receipt remains unmodified as history.

## Root-authorized amended timing plan — recorded before GPU testing

After the equal1-block occupancy query, root explicitly amends the gate: accept197logicalVGPR with private0/unchangedLDS for ONE existing full-operator comparison. Historical192FAIL remains preserved. No achieved-occupancy claim follows. Run baseline/candidate/candidate/baseline processes, each using the existing full2048 actualGGML operator oracles, existing event windows and bounded GDB under shared GPU flock. Keep all numerical/FP64/layout/partial/empty-selection/owned capture-replay guards and cross-arm complete-output comparisons. Followup requires >=1.10x complete-operation speedup and BOTH paired process-round directions; otherwise close without variants. No changed kernels/math/geometry or full-model run. Mechanical runner setup fixes are permitted; no numerical or timing thresholds change.

## Amended full-operation test: measured negative, closed

Original exec session30491 is terminal0; all four GDB inferiors exited normally. Equal complete work ran baseline/candidate/candidate/baseline under shared flock/timeout600s (each compile40s/GDB90s bounded); MAX_JOBS/CMAKE_BUILD_PARALLEL_LEVEL32. Full actualGGML2048 forward+inverseRoPE packet includes pack, fused consumer and separate postRoPE. Existing numerical/FP64/strides/partial-empty-selection/mandatory-provider tests all pass. Each process completes4captures/8replays/0fallback. Every candidate output dump is byte-identical to baseline over3,221,225,472bytes per compared process. No numeric gate changed.

Pooled median event windows: baseline20.19527245ms, lookahead23.811224ms, **0.84814088x** speedup, **17.905% higher latency**. Process medians are20.1578045/23.811224/23.7561827/20.2251167ms; both paired comparisons lose (~0.84657x and0.85136x). Every candidate window is slower than every baseline window. The predeclared amended >=1.10x/both-directions followup gate fails decisively for this packet. These are complete-operation timings, not isolated consumer timing or server TPS.

This closes the hypothesis with an actual correctly computed full-operation result, rather than only the register threshold. Runtime API predicts equal1block for both, but that is not achieved residency. The test does not causally separate extra VGPR lifetime, different placement, LDS delivery or matrix-dependency effects. Do not claim the original192 gate proved the loss. No tuning variants, integration, extra profile or full-model run follows. Source patch remains only in the private worktree; root serving source stays original. Raw full output dumps/binaries remain in the frozen cache artifact; small logs/commands/hash receipt are committed here.
