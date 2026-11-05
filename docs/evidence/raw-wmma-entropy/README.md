# Raw WMMA runtime operand variation

Bench-only diagnostic, not a GEMM or model precision change. Sessions15788 (strict CPU-exact check failed),42857 (bounded numerical checks passed),55304 (steady confirmation passed) are terminal. No settings or power modes changed. Builds/runs used exclusive nonblocking GPU flock and GDB.

## Steady result

A three-second random-operand warmup precedes two ABBA rounds of at least one second per window. Four windows per case give at least four seconds event-timed GPU execution per case. Same wide kernel,256threads/block,80blocks,16 independent f8 accumulators,207VGPR,zero private storage/spills,55,296B dynamic LDS. Runtime lane addressing adds registers relative to the preceding193VGPR occupancy control; both cases here share exactly the same207VGPR kernel.

| Operands | Median window TF/s | Event time total | Window-aligned samples | Mean power | Mean sclk |
|---|---:|---:|---:|---:|---:|
| Uniform fragment entries/lanes |44.361|4007ms|78|53.567W|2.182GHz|
| Per-row/component dyadic variation |38.057|4010ms|79|53.754W|2.130GHz|

The varying case takes1.1656x as long per identical WMMA count (14.2% lower throughput). The original short150ms windows yielded about43vs33TF/s while sensors were ramping; use the steady result instead. Both steady cases report near54W, but these are50ms polls of averaged sysfs sensors with unknown filtering/lag. They do not identify instantaneous clock or causally separate power limiting, operand-dependent execution, or other effects. Do not normalize instruction throughput by these averaged clock samples as if they were exact active-cycle clocks.

Uniform raw44TF/s is an optimistic comparison for real varying fragments. The varying38TF/s control remains above the earlier PRELOADED GU25.8TF/s, so operand variation does not explain the whole gap. This does not establish an achievable GEMM or full-engine ceiling.

## Scope and numerical validation

Four runtime operand pairs are stored in4096B:4pairs*16rows*32BF16values. Uniform controls repeat constants over rows/components; varying values use deterministic integers[-8,8]/16. `lane_stride=0` or32 is a runtime argument of the same kernel. Both cases execute640waves and20,971,520 native BF16 WMMA instructions per dispatch,171,798,691,840 arithmetic operations. All16 accumulator chains are stored and checked. LDS is touched/checked outside the hot loop. ISA has64 WMMA instructions per repeated loop, with no operand-memory reload in that loop; operand loading is outside it. Prologue/address patterns still differ between stride0/32, so this is not a claim of perfectly identical memory traffic.

This is a rank-one uniform versus varying-fragment control, not realistic changing operands at every K tile. All blocks reuse the same small operand set. Full2,621,440 output-word checks include repeated block results, not that many independent random matrices.

The CPU mapping uses the [documented RDNA3 layout](https://rocm-handbook.amd.com/projects/amd-rocm-optimization-guide/en/latest/compiler-builtins/rdna/rdna3-dense-wmma-builtins.html): A rows/B columns follow lane%16; output row=2*g+lane/16 and column=lane%16. A separate one-WMMA-per-pair kernel checks1024 mapped words against integer dot products divided by256. Uniform is exact; varying maximum absolute difference is5.9604645e-8.

The original assumption that this exactly representable CPU recurrence would be hardware-bit-exact was false: the first strict run stopped at -37.9999962 versus -38. Full recurrence checks then measured varying maximum absolute error3.0517578e-5, NMSE3.8139974e-18,51,200 nonexact words. Uniform remains bit-exact. Maximum ULP distance908,066,817 is dominated by expected-zero/tiny nonzero residuals; report it alongside absolute/NMSE errors, not as an ordinary relative-error measure. No internal rounding mechanism is asserted from this experiment. Explicit diagnostic-only gates are map maxabs<=1e-5, full maxabs<=0.01 and NMSE<=1e-10; all outputs must be finite. This is not production numerical qualification.

## Reproduce and provenance

`python3 bench/screen_raw_wmma_entropy.py --run --window-ms 1000 --warmup-ms 3000 --output <private-directory>` acquires the shared lock, compiles with hipcc -O3/gfx1151, samples read-only sysfs power/frequency every50ms, and executes GDB. Default windows are150ms with no warmup. `bench/summarize_raw_wmma_entropy.py <directory>` aligns samples to timestamped BEGIN/END lines and excludes the explicitly marked warmup.

Raw artifacts remain at `~/.cache/ds41-runs/raw-wmma-entropy{,-qualified,-steady}`. Host-only duration options required relinking; device codeobjects differ as containers, but the entire device `.text` is byte-identical between qualified/steady:SHA25631901c9b7457d906a48ddc625675276b636218f2344e85af88be1910383cba05. Resource/ISA receipts and binary hashes are retained. Sysfs power1_input and power1_average are duplicate reporting of the same sensor here, not independent measurements.
