# NPU offload at unchanged BF16 precision: source gate

Close this as the next performance experiment: the public XDNA2 fast matrix path trades BF16 inputs for block floating-point internally, while the unchanged-BF16 API expands matrix multiplication into elementwise MACs and data rearrangement. That provides no supported throughput basis for moving our large GPU projections onto the NPU. This is a source/tool-visibility decision, not a measured NPU performance ceiling or proof that every heterogeneous schedule loses. No installation, compilation, GPU/NPU computation, precision change or power change was performed.

## What this machine exposes

Read-only checks on2026-11-06 show `/dev/accel/accel0` readable/writable by this user, an `amdxdna` device, PCI vendor/device1022:17f0, runtime name `RyzenAI-npu5`, firmware1.1.2.65 and installed XRT2.21.75 libraries/tools. `xrt-smi examine -r platform` reports eight columns and Default power mode. The process belongs to video/render. These checks establish access and runtime discovery, not BF16 kernel correctness or speed.

The current MLIR-AIE [device definitions](https://github.com/Xilinx/mlir-aie/blob/main/docs/Devices.md) explicitly map Strix Halo to `npu2`, eight columns and four compute rows. That matches the platform's visible eight-column class and is the relevant XDNA2/AIE2P source model. The `npu5` marketing/runtime name alone must not be read as fifth-generation AIE arithmetic. All32 compute tiles being available to a program, their operating clock and their actual issue rate remain unmeasured here.

Contrary to the initial path assumption, `~/llm-lab/deps` does not exist. No `aiecc.py` was on PATH, and bounded name searches under `~/llm-lab/{src,envs,cache}`, home, `/opt` and `/usr/local` did not locate an MLIR-AIE/MLIR-AIR/Peano/RyzenAI compiler installation. Existing XRT libraries are not the AIE compiler toolchain. No administrator change is requested for this closed gate. Historical FastFlowLM8K-context tests establish a different, prepared-model runtime; they are not evidence for an open arbitrary BF16 GEMM primitive.

## BF16 and BFP16 are different modes

AMD's [AIE API matrix-mode table](https://xilinx.github.io/aie_api/group__group__mmul.html) marks XDNA2's ordinary BF16 matrix shapes as emulated. Its separate fast8×8×8 mode explicitly uses block-floating-point emulation with an accuracy tradeoff, enabled by `AIE_API_EMULATE_BFLOAT16_MMUL_WITH_BFP16`. Do not treat this mode, an INT8 TOPS number, or the machine's combined131TOPS as unchanged-BF16/F32-accumulate performance.

The [actual BF16 specialization](https://github.com/Xilinx/aie_api/blob/main/include/aie_api/detail/aie2p/mmul_bf16_bf16.hpp) makes the distinction concrete: with that macro enabled it converts operands to `v64bfp16ebs8`; without it,4×8×8 calls `mac_4x8_8x8_bf16`. The [ordinary implementation](https://github.com/Xilinx/aie_api/blob/main/include/aie_api/detail/aie2p/emulated_mmul_intrinsics.hpp) expands256 useful MACs into eight32-lane floating MAC calls plus broadcasts/shuffles. It retains BF16 operands and F32 accumulators, but is not the high-throughput block-matrix operation. Different reduction order would still need an oracle even with unchanged operand precision.

For scale only, assume32 cores,1.5GHz and one32-lane floating-MAC call issued per cycle. This gives `32*1.5e9*32*2 = 3.072e12` useful FLOP/s **before** broadcasts, shuffles, loads, scheduling or synchronization. This is an instruction-budget illustration for that API expansion, not validated device throughput, an official peak specification or a universal hardware ceiling. The project [architecture reference](https://xilinx.github.io/mlir-aie/dev/skills/aie-iron-design/references/architecture/) supplies generic AIE2P geometry/clock context; its larger per-tile matrix ballpark must not override the precision-dependent implementation above.

## Representative workload and bytes

### Format clarification checked on 2026-11-11

The `16` in BFP16 does **not** mean a 15-bit per-value significand.
The [AMD AIE API 2025.2 basic-type table](https://download.amd.com/docnav/aiengine/xilinx2025_2/aiengine_api/aie_api/doc/group__group__basic__types.html)
specifies `bfp16ebs8` as eight 8-bit mantissas sharing one 8-bit exponent:
nine bytes per block. `bfp16ebs16` is sixteen 8-bit mantissas plus one
exponent, seventeen bytes. Neither offers spare per-value significand bits
that would make arbitrary BF16 blocks lossless.

AMD's [Quark BFP16 description](https://quark.docs.amd.com/latest/pytorch/tutorial_bfp16.html)
independently describes the signed mantissa, alignment to the block's maximum
exponent, and rounding away trailing bits. Quark's description supports the
format distinction; it is not a bit-exact oracle for an AIE hardware converter.
An exact residual decomposition could in principle recover lost information,
but would require additional products, conversion and accumulation. No such
pipeline has been measured here, and the fast single-product headline cannot
be assigned to it.

This resolves the specific possible loophole in the earlier source gate.
It does not justify installing the NPU compiler or repeating an unchanged-BF16
offload experiment. No device computation was run for this clarification.

Dimensions below are output-channels M, query columns N and reduction K. FLOPs count multiply-add as two. Byte counts assume BF16 A/B and F32 output, one logical read of each input and one output write; actual tiling, copies and rereads add traffic.

| Operation | M×N×K | Useful GFLOP | A BF16 | B BF16 | C F32 | Sum | Compute time at illustrative3.072TF/s |
|---|---|---:|---:|---:|---:|---:|---:|
| Attention Q_B |32768×2048×1280|171.799|80MiB|5MiB|256MiB|341MiB|55.924ms|
| One shared gate/up projection |2304×8192×5120|193.274|22.5MiB|80MiB|72MiB|174.5MiB|62.915ms|

Two shared gate/up projections therefore take125.829ms at this arithmetic rate, before activation, the shared down projection or transfers. Shared down has the same useful dot count, so the three-GEMM shared branch is579.821GFLOP and188.744ms in that illustration. These are conditional arithmetic times, not measured lower bounds. Reusing the80MiB input between gate/up avoids counting it twice in an ideal branch footprint; it does not make all output/intermediate/tiling transfers disappear.

The existing GPU dense controls are in a much faster service class for these projections. NPU substitution on the dependent Q_B path therefore has no demonstrated benefit. An independent shared branch could theoretically hide slower work behind routed experts, but whether its complete NPU pipeline fits that window is unknown; it would still need graph/owner/fence work and a sustained unchanged-BF16 measurement. The source estimates do not establish a gain, let alone the remaining system acceleration toward1000tokens/s.

## Interoperability is an additional gate

Open software exists: [MLIR-AIE/IRON](https://github.com/Xilinx/mlir-aie) and the [whole-array matrix example](https://github.com/Xilinx/mlir-aie/tree/main/programming_examples/basic/matrix_multiplication/whole_array) expose tiled matrix multiplication, configurable input/output types and explicit data movement. Thus this is not a proprietary-only rejection. If revisited independently, a small existing whole-array BF16→F32 example with the BFP16 macro disabled would be the first numerical/throughput discriminator, before either large engine shape.

The documented [HRX runtime](https://xilinx.github.io/mlir-aie/dev/programming_guide/hrx_runtime/) uses host-mapped buffers with explicit coherence operations and serialized context dispatch. Its [HSA alternative](https://xilinx.github.io/mlir-aie/dev/programming_guide/hsa_runtime/) exposes CPU/AIE mapped buffers, but the documented doorbell blocks until completion. Neither document establishes importing an arbitrary current HIP allocation with cross-device GPU/NPU event ordering. Sharing physical RAM does not establish shared virtual allocations, coherent completion or zero transfer cost.

An engine adapter would need GPU-producer fencing, NPU-visible owner/import or staging, required layout conversion/flush, NPU completion and GPU-consumer visibility. It would retain weights, inputs, outputs and the same model snapshot until both devices finish; cancellation/capture cannot free them early. NPU compute avoids GPU register/LDS contention but still shares host memory, package power and thermal limits. The recent low SMU memory-rate estimate rules out claiming a DDR roof; it does not demonstrate free NPU transfers or independent unlimited compute.

**Decision:** do not install a toolchain or begin an offload implementation for the current performance goal. Keep the open example as a future precision-qualified experiment, not a recommended shortcut. Fast BFP16 or INT8 results would answer a different precision question and need separate authorization and quality evaluation.
