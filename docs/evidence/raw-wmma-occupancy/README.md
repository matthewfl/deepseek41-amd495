# Raw WMMA occupancy diagnostic

This is a BF16-input/F32-accumulation instruction-issue control, **not GEMM performance or a physical occupancy measurement**. Same balanced policy, no device controls changed. Sessions67730,73999,29852,70556 all terminal; final GDB70556 exit0. Exclusive nonblocking GPU flock serialized builds/tests.

| Control | Threads/block | Blocks | Independent f8 accumulators | VGPR | Private/spills | Dynamic LDS | Median window TF/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| Reference |128|160|8|129|0/0|0|44.625|
| Wide |256|80|16|193|0/0|0|45.219|
| Same wide kernel |256|80|16|193|0/0|55,296|45.679|

The wide kernel's 128 accumulator words plus 55KiB LDS allocation do not by themselves cap register-only WMMA near the earlier PRELOADED GU25.8TF/s. Actual GU still differs:253VGPR, hot-loop LDS operand delivery, control and other instructions. The result does not rule out their combined residency/scheduling effect. API active-block estimates (11,3,1 respectively) are preserved in the log and are not treated as measured physical occupancy.

All cases execute640waves and20,971,520 native BF16 WMMA instructions per dispatch (171,798,691,840 operations). The16-accumulator case uses2048iterations versus4096 for8accumulators. Four runtime-loaded operand pairs rotate through the instruction stream. Full output comparison is exact against a CPU recurrence using exactly representable inputs/products/sums. Dynamic LDS is touched, synchronized and checked outside the hot loop; volatile accesses prevent elimination. Both wide launches use identical device code. All output words pass, not merely samples.

Two rounds of reference,A,B,B,A,reference give four windows per case, each at least150ms of event-timed GPU execution (at least600ms total per case). There is modest drift; the conclusion is absence of a large allocation-only regression, not a claimed1% advantage. Final source uses named accumulators plus an empty register-operand boundary after each operand-ring round in both reference and wide controls. The barrier emits no instructions; it constrains compiler scheduling.

## Compiler failure preserved

The first default-launch-bound build passed numerical checks but wide performance was9.84TF/s without LDS and11.89TF/s with LDS. It reported185VGPR and772B private storage with360 VGPR spills. Optimized device LLVM IR contained **zero allocas**, so it was genuine register allocation spilling, not an addressable-array/SROA failure. Named accumulators plus the round boundary alone did not fix it (same772B private;1048 spill metadata count). Those timings are confounded and must not be called occupancy findings.

The single final repair was explicit `__launch_bounds__(256,1)` matching the actual maximum launched group size. Default optimized IR specified `amdgpu-flat-work-group-size=1,1024`; final metadata specifies maximum256 and193VGPR/private0/spills0 for wide. This establishes the empirical compiler constraint repair, not a general interpretation of launch-bound occupancy semantics.

## Reproduce

`python3 bench/screen_raw_wmma_occupancy.py --run --output <private-directory>` acquires the shared nonblocking GPU lock, compiles with `/opt/rocm/bin/hipcc -O3 --offload-arch=gfx1151 -std=c++20`, and runs under GDB. Raw artifacts remain at `~/.cache/ds41-runs/raw-wmma-occupancy` including original and final binaries, optimized IR, ISA and source snapshots. Metadata extraction used `llvm-objdump --offloading <binary>`, then `llvm-readobj --notes <binary>.0.hipv4-amdgcn-amd-amdhsa--gfx1151`; disassembly used `llvm-objdump -d --mcpu=gfx1151` on that object. Full ISA contains runtime operand loads, accumulator WMMA chains and volatile LDS accesses; final metadata has no scratch.
