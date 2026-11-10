# A matched ROCm 7.14 vendor-library discriminator

Prepared only. No GPU execution, production-library change, download or installation.
The existing system math stack identifies itself as ROCm 7.2.4. Older Ollama
libraries are 7.2.1 and the retained Nix runtime is 7.2.3. However three preserved
container layers contain the complete `rocm-sdk-core`, `rocm-sdk-libraries` and
`rocm-sdk-device-gfx1151` wheels at **7.14.0**, including their gfx1151 math assets.
This is a genuinely different library population from previous rocBLAS/Lt tuning.
The 7.14 profiler alone did not upgrade the production math libraries.

## What the earlier experiment actually tested

`bench/prefill_bf16_lt.cu` uses column-major T/N GEMM, matching the production
row-major weight convention: BF16 operands and BF16 result with F32 accumulation.
It decodes original synthetic MXFP8 weights exactly, rounds F32 activations to
BF16, and promotes BF16 results to graph F32. The old Lt screen asks for up to
16 heuristic algorithms with a 256 MiB workspace ceiling and three short samples
per candidate. rocBLAS uses GEMM_DEFAULT. This is not exhaustive algorithm tuning
and does not test a different transpose/layout convention.

The frozen executable and GGML converters are preserved in
`~/.cache/ds41-runs/bf16-compute-roofline/`. Its RUNPATH identifies that directory
and `/opt/rocm/lib`; current loader resolution confirms system math libraries.
The historical manifest pins GGML DSOs and compilation, but does not independently
pin every historical vendor DSO. Historical library version identity should not
be overstated. The new comparison pins actual resolved math/runtime bytes.

## Prepared comparison

Run `python3 bench/prepare_rocm714_vendor_comparison.py --output NEW_DIRECTORY`.
This performs CPU-only ELF/dependency checks and writes a JSON command plan. It
never runs the benchmark. The first receipt is
`~/.cache/ds41-runs/rocm714-vendor-plan-v1/PLAN.json`.

After the active full-server profile releases the GPU, review the plan and run
its commands sequentially under the shared `~/.cache/ds41-gpu.lock`. Apply each
arm's exact set/unset environment, plus each command's `DS41_VENDOR_MAPS` output.
Every command uses GDB with a terminal syscall catch to capture the inferior's
actual `/proc/PID/maps` before exit. Require normal exit and numerical checks;
abort at the first failure. Do not run both arms concurrently.

Four process-order passes A/B/B/A each test these exact shapes:

| Role | M | N | K | Groups |
|---|---:|---:|---:|---:|
| Query expansion Q_B |32768|2048|1280|1|
| Attention output-B |5120|2048|8192|1|
| Attention output-A |1024|2048|4096|8 distinct weights|
| Packed shared gate OR up |2304|8192|5120|1|

Both arms use the same frozen executable, payload generation and converters.
The system arm resolves all vendor libraries from `/opt/rocm`. The new arm uses
coherent 7.14 math AND HIP/HSA libraries from the retained wheel, rather than
silently mixing a newer rocBLAS with an older runtime. Every ELF relocation
succeeds in both prepared arms; actual runtime execution remains unqualified.
Required 7.14 assets include the gfx1151 Tensile `.co`/`.dat.zlib` files and
`blas_lib_gfx1151.kpack`. They remain at their original relative paths. Nothing
is copied, symlinked into system locations or enabled for the service.

The shared SONAMEs are hipBLAS3, rocBLAS5, hipBLASLt1 and HIP7. The 7.14 rocBLAS
also depends directly on hipBLASLt, unlike the inspected system rocBLAS. The
new runtime additionally resolves kpack, rocprofiler-register, COMGR and HSA
from its own wheel. SONAME/ELF compatibility is necessary, not proof of working
GPU dispatch or capture compatibility.

This initial discriminator records the existing fixture's short GEMM AND
complete-operation timings, including its identical conversions and copies.
It is deliberately not a long tuning sweep. A prospective material win needs
one follow-up in the same fixture's sustained `DS41_BF16_ROOFLINE=1` mode before
any integration recommendation. Report short/sustained times separately.
The process plan caps each command at 90 seconds; a stall is an investigation,
not an automatic repeated run.

The frozen fixture rejects nonfinite results and prints full cross-library
NMSE plus independent FP64 spots. The planned external screening gates are
full NMSE <=1e-6 and each FP64 NMSE <=1e-4, declared before execution. These
are new screening thresholds, not previously enforced assertions in this older
fixture. This does not replace guards, immutable-input checks, current-engine
numerical tests or model-quality qualification before integration.

## Budget and limits

The current detailed profile attributes 273.941 s, 25.58% of its own HTTP wall,
to all dense GEMMs. Q_B/output-B/output-A together account for 155.259 s.
A hypothetical 20% duration reduction in those three roles removes 31.052 s
from that instrumented population, not from the untraced baseline. Faster
library dispatch could also affect shared and Engram projections, but HC is
true F32 and index-query has a separate F32-output path; do not apply one BF16
ratio to the whole dense family.

The current native expert path is custom, so a library replacement does not
accelerate it automatically. A positive result could motivate the separately
preserved complete-cost native rocBLAS control, charging expansion, gathering,
FP8 numerical boundaries and workspace lifetimes.

The initial comparison changes the coherent user-space stack, not only one DSO;
any observed gain is not yet attributed specifically to a GEMM implementation.
Power policy and numerical precision stay unchanged. Output-A in the old fixture
uses its historical F32 packing step; current production already has direct
strided BF16 packing. Its whole-operation result therefore is a matched old
fixture control, not a production dispatch prediction. No tensor-layout change,
fused operator, full server throughput, capture or memory-admission result is
established by this plan.
