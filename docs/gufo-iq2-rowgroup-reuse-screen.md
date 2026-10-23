# Gufo dedicated DS4 expert reuse screen

Upstream Gufo was fetched without resetting its existing checkout: refs/remotes/audit-20261023/HEAD=5c8bb39, original worktree HEAD89d6185. Its dedicated IQ2/Q2 expert kernels are unchanged between those commits; the DS4 backend delta concerns runtime behavior. [Issue155](https://github.com/gufo-org/gufo/issues/155) describes earlier expert tuning. Its6.3% Q2 share is a different workload/profile denominator, not a matched comparison to this runtime. [PR221](https://github.com/gufo-org/gufo/pull/221) records rejection of mapped weight placement; it does not add a new fast expert kernel.

The concrete reused implementation is `src/models/deepseek_v4_flash/kernels/rocm/detail/ds4_rocm_iq2_gate.hip.hpp::moe_gate_up_mid_decode_lut_qwarp32_kernel`:8lanes per row,128outputrows per256-thread CTA, four sequential32-row groups, and a shared2KiB IQ2 lookup table. Our baseline uses32lanes/row,4rows/128-thread CTA and the global lookup. The previous failed shared-table experiment covered only4rows, so this is a meaningfully different reuse/amortization screen.

Gufo's original arithmetic consumes Q8_K (one activation scale per256values), so it is not a drop-in for our Q8_1 scales per32values. This adaptation retains the existing `vec_dot_iq2_xxs_q8_1_grid` helper unchanged: each32 subblock still has its own Q8_1 scale, IQ2 sign/grid decode and ls, integer multiply/divide truncation, and block-scale product. It adopts only Gufo's scheduling/shared lookup. F32 block association changes through the8-lane reduction. Routing/SwiGLU/hidden Q8 quantization/down remain the original complete pipeline. MIT copyright/permission notice and exact upstream function provenance are retained in the experimental header.

## Numerical and performance screen

The standalone source `tests/runtime/screen_gufo_iq2_rowgroup.cu` uses official D5120/H2304/R6,30independent compact/native experts, q1–5 and compact/approximately6%native/allnative mixtures, three rotated trials each. q1 uses the actual shared-activation native path; later widths use launch_batched. Encoded bytes, input precision and workspace are preserved. Input magnitudes vary by powers of two across32-value blocks, exercising different Q8 scales. The separate baseline kernel/full pipeline is the oracle; acceptance requires NMSE<1e-6 and maxabs<=max(1e-5,.002*reference_peak), plus finite outputs. Allnative must remain bitexact. No model or hardware settings were loaded/changed.

All45cases passed. Maximum full-output NMSE was1.17056230571e-8, maximum absolute error.0104265213. Allnative was bitexact. This is not a full model quality qualification; it is enough to avoid rejecting a candidate solely for benign F32 nonidentity. An independent source review verified segment/block/Q8 indexing, subgroup reduction, table size and uniform early-return/barrier safety.

Whole-pipeline event medians, milliseconds:

| q | Compact baseline | Compact candidate | Mixed baseline | Mixed candidate | Native baseline | Native candidate |
|---:|---:|---:|---:|---:|---:|---:|
|1|.360176|.378912|.361936|.392600|.770185|.767601|
|2|.687808|1.068905|.789424|1.093897|1.467361|1.521337|
|3|1.047721|1.553417|1.141169|1.586737|2.202042|2.226066|
|4|1.371185|1.915082|1.522345|2.007593|2.893786|2.926426|
|5|1.688401|2.321994|1.857769|2.404042|3.586770|3.573546|

Baseline/candidate timing order alternates across trials, with five complete pipeline repetitions per event interval. The allnative control bypasses both compact numerical kernels and shows small drift. The compact/mixed regressions are substantially larger. Compiled resources: baseline77VGPR/0LDS, candidate82VGPR/2048B LDS; both zero private memory and spills. Thus there is no accidental spill or oversized LDS bug to repair. The original Gufo layout significantly increases work per thread and reduces CTA count; these costs outweigh amortized lookup-table setup for this geometry/activation codec.

[Raw CSV](evidence/gufo-iq2.csv), [numerics](evidence/gufo-iq2.log), and [compiled resources](evidence/gufo-iq2-resources.json) are preserved. Build with hipcc -O3 -UNDEBUG -DGGML_USE_HIP --offload-arch=gfx1151 -std=c++20 and current ggml/src/include paths, under shared flock. No production implementation is promoted. This result rejects the measured adaptation, not every upstream kernel or alternate quantization recipe; no further parameter sweep is justified from it.
