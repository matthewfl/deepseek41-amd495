# Compiler-generated fused IQ2 gate/up control

This is a new private Triton 3.8 lowering of the profiled IQ2-to-BF16-to-WMMA
path, not an engine integration or throughput improvement. Production remains
unchanged. The current production trace attributes 56.2% of sampled wave time
to matrix cores and 37.4% to stage frontiers; replacing only a packet wait
cannot explain the whole gap. This control lets a different compiler choose
decode layouts, operand staging and matrix scheduling together.

The fixed tile is M64/N64/K64, eight waves, BF16 operands and F32 accumulation,
with both projections and clamped SwiGLU in one kernel. Identity routing and a
single expert deliberately limit the first qualification; gathered inputs,
mixed formats, down projection and complete FFN costs are not covered.

Two-stage compilation has 256 VGPRs and 156 private bytes / 38 VGPR spills.
Removing the pipeline's next-iteration live state through one-stage compilation
gives 210 VGPRs, zero private/spill bytes and 8192 bytes dynamic LDS. This is
not an isolated tile comparison against production's M128/N128 implementation.
Both use BF16 WMMA with F32 accumulators. Compile artifacts and resource
counts are retained in the adjacent JSON receipts.

The first numerical attempt failed at `import torch` because the historical
environment needs unavailable `libmpi_cxx.so.40`; no GPU work occurred. Rather
than install or repair that unrelated environment, the maintained probe loads
the compiled code objects directly through HIP's module API. It needs NumPy
and Triton but no PyTorch. The second attempt completed normally under GDB,
the shared GPU lock and a 120-second deadline.

All 23,592,960 decoded BF16 weight words match the independent CPU decoder
bit for bit. All 294,912 hidden outputs are finite, full-output NMSE against
the CPU reference is 7.7044e-8, and 32 independent FP64 spots match after BF16
rounding. Inputs remain immutable and repeated output is bitwise stable.
No suballocation redzones are supplied yet; this is not integration-qualified.

The single-expert M2304/N128/K5120 kernel takes a median 0.68238 ms across five
ten-call event windows, or 8.851 useful TF/s. No matched production launch,
thermal ABBA or grouped-expert comparison was performed. Do not compare this
number directly with the eight-expert production fixture or report a regression
or gain from that mismatch. It establishes a working numerical control only.

Next discriminator: qualify equal grouped expert counts, routing/operand
residency, bounds/guards and matched production outputs, then compare complete
GU including required gathering and its canonical hidden edge. Stop if it does
not show a substantial complete-operation gain; no model run is justified by
the standalone number. No additional tile sweep follows from lower resource
counts alone.

Reproduce with unique output paths:

```sh
~/llm-lab/envs/vllm/bin/python bench/compile_triton_iq2_gu.py /tmp/gu-compile --stages 1
OMP_NUM_THREADS=32 OPENBLAS_NUM_THREADS=32 flock ~/.cache/ds41-gpu.lock \
  timeout 120s gdb --batch -ex run -ex 'thread apply all bt' --args \
  ~/llm-lab/envs/vllm/bin/python bench/check_triton_iq2_gu.py /tmp/gu-numerical
```
