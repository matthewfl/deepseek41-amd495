# Profile-driven Q_B workgroup raster control

CPU compilation gate passes. The previous transpose flag was ineffective; this control explicitly changes only the flattened workgroup-ID mapping. The LLVM23 within-pair ISA differs in exactly two scalar shift instructions; all subsequent instruction bytes, descriptor extents/flags, matrix arithmetic, prefetch schedule, and canonical BF16 output stores are identical. See compile-gate.json for exact pins and differences.

Original LLVM24 remains a separate reference. It is not claimed equivalent in instruction scheduling/resources to LLVM23: original239VGPR/16SGPR versus both controls244VGPR/20SGPR. Within-pair controls have identical resources and no spills.

The mapping changes weight-fast traversal (256 weight tiles) into token-fast traversal (16 token tiles) without changing the matrix dimensions or operand layout. It tests whether cross-workgroup weight reuse improves the profiled staging stalls. It does not assume DRAM saturation or guarantee cache residency.

Compatibility edits are restricted to removing four optimizer promise annotations and widening three positive constant descriptor extents to the older intrinsic's i64 API, including its declaration/name. All extents fit 32bits; emitted gfx1151 descriptor words remain identical, with stride0 and flags822243328. No floating-point operation, type, or boundary is changed.

Prepared native-HIP host loads original LLVM24, LLVM23 baseline, and LLVM23 remapped modules into one process, with the same deterministic BF16 operands and rocBLAS F32-accumulation/BF16-output control. Every arm must pass full67,108,864-element CPU-reference comparisons,64FP64 checks, immutable inputs and guards before/after timing. Planned bounded timing uses32seconds aggregate warmup, then three order-reversed650ms windows per arm with read-only frequency/power sampling, flock and GDB. No GPU execution has occurred at this gate. Actual artifacts/host are under ~/.cache/ds41-runs/iree-qb-late-raster-v1; the original module remains frozen under iree-qb-compile-v2.

## Measured result

The raster improves the paired LLVM23 control by **1.320×**:10.1596ms →7.6956ms, while all67,108,864 BF16 words match exactly before and after in a separate3.21s numerical-only qualification. Main timing completed normally under GDB in24.40s; loaded native HIP/HSA/hipBLAS/rocBLAS and source/binary pins were verified unchanged. All inherited full-reference,64FP64, input-immutable and guard checks passed.

| Arm | Forward window ms | Reverse window ms | Mean ms |
|---|---:|---:|---:|
| rocBLAS |7.1798|6.9456|7.0627|
| Original LLVM24 |11.6294|11.5290|11.5792|
| LLVM23 baseline |10.2146|10.1045|10.1596|
| LLVM23 token-fast |7.6417|7.7496|7.6956|

This establishes a substantial cross-workgroup locality effect for this kernel, with only two ISA shifts changed. It does not establish which cache level accounts for the gain; no physical DDR counters or per-dispatch ATT were collected. The mapped kernel remains8.96% slower than rocBLAS, fails the1.20× production-integration gate, and is **not enabled**. No new tile or arithmetic variant was searched.

Actual protocol was3s warmup per arm and two≥1s timing windows per arm in order roc/original/baseline/mapped/mapped/baseline/original/roc. Whole-run median reported GPU clock was2.028GHz; it is not an arm-resolved or long-server frequency measurement. This short isolated result must not be used as a sustained1.512GHz/~54W full-server throughput claim.

Reproduction is CPU-only until separately launched: `bench/prepare_iree_qb_late_raster.py` pins the original IR and applies only recorded compatibility/mapping edits, then builds both modules and the maintained `bench/check_iree_qb_late_raster.cpp` native harness. The harness defaults to full qualification and timing; `DS41_NUMERICAL_ONLY=1` skips timing and retains direct full-output equality checks. Run controllers and exact pinned receipts are included; generated large IR/binaries stay outside Git. The first timing run predated the additional direct equality assertion; the separate numerical-only run applied it to exactly the same module binaries.
