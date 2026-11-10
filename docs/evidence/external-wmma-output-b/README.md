# External WMMA Output-B: correct fixed configuration, no material gain

**Closed negative at the complete-adapter gate.** No production dispatch changed,
no Q_B kernel was compiled, and no tuning variant followed. Source review:
[external source gate](../../design/external-wmma-gemm-source-gate.md).

One pinned upstream configuration from adelj88/rocm_wmma_gemm
`ea3aa74fc984b9d1ef7c48b86cdcc45c93b732b2` was instantiated without editing the
upstream kernel. MIT notice is retained under third_party/licenses and NOTICE.
The source benchmark's output/accumulator coupling was respected: **F32
accumulation**, F32 temporary, canonical F32→BF16→F32 conversion. Its published
16-bit-accumulator throughput is not a comparison for this experiment.

## Static gate and observed scheduling

ROCm7.14 LLVM23 compilation retained BF16-input/F32-accumulation WMMA,167logical
VGPRs (169allocation),33SGPRs,64,512B LDS, zero private storage and zero spills.
CTA is512threads, tile256×192×64, grid220×1. The compiler occupancy comment8 is
not measured physical residency. The exact Arow/Bcol/Ccol operand storage is
unchanged: no pretranspose, offline weight relayout or different BF16 inputs.

The K64 loop contains48WMMA instructions. Seven128-bit raw-buffer loads for
next-tile operands are interleaved with the first seven WMMA operations; the
remaining41WMMA operations precede VMEM drain, barrier, LDS stores and a second
barrier. Thus the distinctive distributed-prefetch/single-LDS source schedule
survived compilation. This is an ISA fact, not evidence it hides every memory
wait. The instructions and source/resource hashes are retained with the receipt.

M and K divide the CTA tile. N2048 pads to2112 issued columns: useful
**171.79869184GF**, versus external **177.16740096GF** including3.125% padding.
All quoted TF/s below use useful work, not the padded numerator.

## Numerical and execution gates

Resource compile original9603, complete host/kernel build25302 and GPU/GDB32840
all terminated successfully. GPU execution held the common flock; no parallel
benchmark or power-mode change was introduced. Both controls use coherent7.14
rocBLAS/Lt/HIP/HSA, with Lt solution898 fixed rather than searched again.
Actual inferior maps and exact build/source/binary paths/hashes are retained.

Before timing and again afterwards, each alternative passed full10,485,760-word
finite/NMSE checks versus rocBLAS,64independent FP64 dots using actual BF16
operands and unchanged1e-5NMSE gates. External full NMSE was3.9299563e-9,
maxabs0.0078125; Lt full NMSE3.2997159e-9. Both FP64 sample NMSEs2.6374329e-6,
including BF16 result rounding. The external F32 scratch prefix/suffix guards
remained intact. Original MXFP8 weights, original F32 activations and converted
BF16 operands remained unchanged. This is not full-model quality qualification.

## Timing with all canonical edges charged

Thirty seconds of three-arm whole-operation replay preceded the final windows.
Three raw-GEMM windows and six whole-operation windows per arm rotate order.
The helper targets600ms by calibrated repeat count; actual event totals, rather
than a false minimum-per-window assertion, are in results.json. Whole-operation
sums were3.578–3.594s per arm; raw sums1.783–1.825s.

| Arm | Raw GEMM ms | Useful TF/s | Complete operation ms |
|---|---:|---:|---:|
| rocBLAS default |8.4483|20.335|10.0661|
| Lt898 |7.1027|24.188|**8.5696**|
| External fixed F32-accumulator kernel |6.9838|24.600|8.6974|

The complete operation includes original MXFP8 weight decoding, F32 activation
conversion to BF16, GEMM and canonical BF16-result promotion to F32. External
also pays for its F32 temporary and F32→BF16 result conversion. Scratch is
41,943,040B plus512B guards. No conversion or input preparation is given free to
the candidate. Raw external timing excludes its extra result cast and must not
be presented as complete inference work.

External raw GEMM is1.0170× Lt898, but complete-operation ratio is**0.9853×**
(~1.49% slower), failing the predeclared1.20× materiality gate. Its genuinely
different load/compute schedule does not establish a meaningful F32-accumulation
win for this shape once padding and transport are included. This closes the
fixed selected configuration, not every possible upstream configuration.

Filtered50ms telemetry after warmup through the final window: clock median
2.105GHz (1.988–2.183), power median54.001W (53.962–54.077). This is not the
full-server profile's1.512GHz operating history. No clock normalization or
cross-run TF/s adjustment was performed. Both power files report one sensor.

## What can and cannot carry over

The useful transferable observation is architectural: global operand prefetch,
LDS fragment replenishment and matrix issue can be explicitly interleaved in
unmodified open code while retaining F32 accumulation and legal resource use.
This trial supplies **no measured meaningful benefit** to transfer to compressed
expert kernels. Those kernels additionally decode codes/scales, gather routed
rows and have different register/LDS pressure. Porting this schedule would need
its own profile-supported hypothesis and complete-cost control; it is not a
recommended immediate implementation based on this negative result.

Reproduction and retained evidence:

- `device-compile.json`: exact one-instance resource compile, no GPU.
- `build.json`: separate selected kernel and host fixture compile/link commands.
- `bench/external_wmma_output_b_kernel.cu`: one fixed upstream instantiation.
- `bench/external_wmma_output_b_host.cu`: three-arm adapter/quality/timing fixture.
- `bench/run_external_wmma_output_b.py`: explicit run, coherent runtime,
  flock/GDB/time-bound process, read-only sensors and actual mapping checks.
- `bench/analyze_external_wmma_output_b.py`: CPU receipt generation.
- `pins.json`: all upstream headers/config/license, ISA and actual run artifacts.
- Raw artifact `~/.cache/ds41-runs/external-wmma-outputB-v1`; resource artifact
  `~/.cache/ds41-runs/external-wmma-outputB-source-v1`.

The recipe uses the pinned cache checkout and immutable library/fixture paths;
restore those exact dependencies before reproducing. It is deliberately not a
production build/install script. There is no outstanding GPU job or automatic
follow-up.
