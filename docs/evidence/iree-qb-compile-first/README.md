# Default IREE gfx1151 Q_B: numerical pass, material timing gate fails

One fixed compiler control, no autotuning or engine integration. Source research [pin](source-gate.md) is newer than the installed official PyPI3.13.0 wheels: compiler AND runtime report3.13.0rc20261016 / IREE89ece87b89852100c0a4ac3d515e14842d090967 / LLVM24git. All six wheel hashes were independently checked against official PyPI metadata; [compile gate](compile-gate.json) retains URLs/digests. No system packages or unrelated environments changed; isolated environment is `~/.cache/ds41-envs/iree`.

Original named `linalg.matmul_transpose_b` spelling failed parsing before lowering; [failure](v1-parser-failure.log) is preserved. v2 mechanically expresses the identical contraction as generic mapsX(n,k),W(m,k),C(n,m), BF16 extension and F32 multiply/add. No transpose, precision, geometry or tuning alternative was introduced. Fixed O2 single-thread compilation under shared GPU flock took0.566s and emitted actual gfx1151 wave32 BF16/F32 WMMA. Default Strix Halo TileAndFuse configuration is128×128 output tile/K32/128threads/two-stage prefetch. Resources239VGPR/16SGPR/18432LDS/private0/spills0. One dispatch fuses canonical integer BF16 RNE; no global F32 intermediate or transpose owner. Generated instruction ordering overlaps next packet loads with current matrix work. These are source/ISA facts, not performance predictions.

Native-HIP host qualification uses the frozen generated HSACO, three global-pointer argumentsX/W/Y (24bytes), grid4096×1×1/block128×1×1 and64-byte aligned guarded payloads. It does not use the installed IREE runtime VM or SDK. Independent source/ABI/runner review passed before execution; [numerical plan](numerical-plan.md) and fixed source were committed before GPU launch. No generated device code changed.

Original session13100 exited0 normally in16.465s, GDB inferior641482 exited normally, both locks released. All binary/source/library pins unchanged; actual maps prove native `/opt/rocm` HIP/HSA/hipBLAS/rocBLAS and the expected CPU OpenBLAS. Full264-byte50ms GPU telemetry is retained without causal power interpretation. No retry or additional variant.

Numerical checks before AND after timing pass: all67,108,864 output words finite/nontrivial, full independent CPU F32 SGEMM plus canonical BF16 reference,64 FP64 spots, NaN-poisoned output reexecution, guards and full immutable input copies. CPU-vs-rocBLAS NMSE1.79175e-10, CPU-vs-IREE1.80997e-10, cross2.89714e-10; all below the inherited1e-7 gate. Both GPU64-spot FP64-rounded maxabs0. Full-array maxabs0.125 and91,166–92,207 differing BF16 words are explicitly preserved: this is NOT bitexact qualification. No threshold was relaxed or fitted after data.

| Two-round window result | rocBLAS baseline | IREE default |
|---|---:|---:|
| Median event mean ms |7.096598360|11.799281756|
| Useful TFLOP/s |24.208597|14.560097|
| Round0 mean ms |7.111434142|11.795864662|
| Round1 mean ms |7.079076369|11.799281756|

Exact useful work is171.79869184 GFLOP/call. Both arms received matched3seconds active warmup; each ABBA window includes>=1second GPUevent activity. Round baseline/candidate ratios0.602875 and0.599958 both fail the predeclared>=1.20 gate. All8windows, CPUwall, calls, drift, fullnumerical results and pins are in [analysis.json](analysis.json); reproduce with `python bench/finalize_iree_qb_module.py` on the retained artifact `~/.cache/ds41-runs/iree-qb-compile-v2/run-v1`.

Decision: no integration/default change or performance claim. The qualified default compiler-generated kernel loses this exact pure-BF16 Q_B control. This does not establish a universal IREE ceiling, does not test alternative tuning specs, and does not qualify IQ2/Q2 decoder fusion. MXFP8 weight decode and F32 graph-storage restore remain outside this standalone BF16 GEMM scope. No full-PREP/model saving, TPS projection or new GPU experiment follows automatically.
