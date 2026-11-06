# Skinny FP32 HC projection: bounded library control

The latest four-stream profile spends35.098584s in the10704-call scalar F32
MT32x32x8 symbol previously source-attributed to HC. That symbol total is not
an exact census of the single shape. Earlier exhaustive library tuning covered
BF16, leaving this true-F32 operation untested. This control preserves F32
weights, activations, accumulation and output; it does not use BF16/TF32.

For M24,N2048,K20480,TN, default hipBLAS GEMM takes2.5837/2.6267ms in
alternating150ms windows. The best of four returned Lt heuristic algorithms
(index3 in this process, zero workspace) takes1.7641/1.7240ms:1.494× faster,
33.1% less time. These are means of the two windows per arm, not a complete
algorithm/tuning sweep. All49152 output words match bitwise on deterministic
dyadic random inputs, and64 independently accumulated FP64 spots are exact.
Both compile and GDB processes exited0 under the shared GPU/build flock.

Transferring the ratio to the entire35.10s symbol bucket would save only11.60s.
That is a conditional subtraction, not a server forecast: the maintained
actual-HC graph, real weights, allocator placement, rounding/Sinkhorn output,
replay and exact production symbol must be qualified before integration.
No production code or dispatch was changed, and no full-model rerun is justified
by this control alone. This is a useful library candidate for accumulated
improvements, not the main route from466 to1000TPS.

Source: `bench/hc_f32_lt_control.cu`, adapted from the existing index-query
library harness. Reproduce build with `/opt/rocm/bin/hipcc -O3
--offload-arch=gfx1151 bench/hc_f32_lt_control.cu -lhipblas -lhipblaslt -o OUT`;
run the binary under GDB and the shared flock. `plan.json` pins the source,
shape, profile symbol and precision; `receipt.json`, `build.log` and `gdb.log`
retain the complete result. No GPU job remains from this control.
