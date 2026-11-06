# WMMA VGPR-bank allocation: deferred compiler lead

A newly identified compiler issue matches the operand-bank pattern in our retained raw, canonical GU and corrected Q2 code. Keep it as a bounded compiler lead, not a new kernel campaign: the reported effect is approximately6% of a WMMA-limited component, and it does not explain the much larger system performance gap. This audit only reads existing assembly, compiler help/strings and primary upstream sources. No compilation, GPU test, register padding or inline assembly was introduced.

## Upstream evidence and precision scope

[LLVM issue204254](https://github.com/llvm/llvm-project/issues/204254), open when checked2026-11-06, reports dependent `v_wmma_f32_16x16x16_f16` timing on Radeon8060S/gfx1151:32 shader cycles with three distinct source-start residues modulo4 versus34 cycles when operands collide. The issue attributes this to VGPR operand allocation, not LDS bank conflicts. It suggests the same reasoning applies to other eight-VGPR WMMA variants, but the actual reproducer uses F16→F32. Our BF16→F32 impact is therefore an inference to test, not an established34-cycle measurement here.

[PR205530](https://github.com/llvm/llvm-project/pull/205530) is also open. Its proposed changes record WMMA bank siblings in pre-register-allocation optimization and use allocation hints in register selection. An open proposal is not an installed fix or a stable tuning flag.

## Existing machine code matches the structural concern

The [CPU-only census](../evidence/wmma-vgpr-bank-source-gate/operand-bank-census.json) records exact input paths/hashes, static instruction counts and examples. It parses the three **read** operands (src0,src1,src2), rather than counting a separate destination as a fourth bank.

| Retained function | Static BF16 WMMA instructions | Source-start modulo4 pattern |
|---|---:|---|
| Actual-operand raw `operand_ring<16>` |64|All64 `(1,1,1)`|
| Canonical weight-reuse `diagnostic_gu` |16|All16 `(1,1,1)`|
| Qualified corrected Q2 BIG `q2_register_down<128,64>` |32|All32 `(1,1,1)`|
| Qualified corrected Q2 SMALL `q2_register_down<64,32>` |16|All16 `(1,1,1)`|

For example, canonical GU emits `v_wmma_f32_16x16x16_bf16 v[73:80], v[153:160], v[161:168], v[73:80]`: source starts153,161,73 all have residue1. These are static code counts, not dynamic dispatch counts or proof every instruction pays an exposed stall. The Q2 codeobject hash matches the retained corrected ATT provenance; this is not the obsolete private40-byte Q2 baseline. Raw and canonical artifacts retain their own scopes and are not silently relabeled as a newly measured full engine.

This finding is independent of previous LDS padding/conflict audits: changing LDS address banks cannot change the VGPR numbers selected by the compiler.

## Installed compiler visibility

The installed AMD Clang reports22.0.0git, revision `f58b06dce1f9c15707c5f808fd002e18c2accf7e`. It is statically linked to LLVM components. CPU-only `strings` searches of `/opt/rocm/llvm/bin/clang` and `/opt/rocm/llvm/lib/libLLVMAMDGPUCodeGen.a` found no `WMMABank`, `wmma-bank`, WMMA-hint or bank-siblings markers. `llc --help-hidden` lists the generic `--amdgpu-enable-pre-ra-optimizations` pass switch, but no dedicated WMMA-bank switch. Generic RegBankSelect options address a different compiler stage; they are not evidence of this physical-VGPR-bank allocator fix. No local compiler source cache was found in the bounded search.

These negative string/help checks do not prove a backport is absent: optimization can remove names and a downstream change need not retain upstream identifiers. They establish that no usable installed control or fix was discovered. The retained emitted assembly itself still has the collision pattern. A future compiler comparison would need pinned revisions and actual output/resource inspection, not merely enabling the existing generic pre-RA pass.

## Budget and decision

The reported34→32 cycle change is a1.0625× WMMA throughput improvement, or a5.882% reduction in the affected serialized service time. It is not a6% reduction in whole inference. Even transferring that elapsed reduction to **all**182.924 seconds of compact GU in the old1054.520-second trace would save10.760 seconds, about1.02% of old wall; actual compiler-only exposure could be smaller. This is an optimistic scope illustration, not a universal speed ceiling for all affected kernels or a serving forecast.

The recent full/bypass probes' approximately17 raw timing ticks must remain raw ticks. Their numerical coincidence with half of34 does not calibrate shader cycles, timer frequency, latency, issue interval or causal bank penalties. No conversion is justified without a matched timer/instruction experiment.

Do not add arbitrary dummy registers, fixed-register inline assembly or source padding now. Canonical GU already sits near the architectural register limit; allocator gaps can alter occupancy or cause spills, offsetting a small issue benefit. Revisit only as one pinned compiler-level control after an upstream fix or a clearly scoped backport is available, with unchanged arithmetic, full correctness, resource/ISA checks and matched complete-operation timing. The current action is documentation and deferral.
