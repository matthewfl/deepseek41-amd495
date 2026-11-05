Private MMB compiler-mode A/B, November4,2026. Rejected as a major performance
improvement; no production flags, installed libraries, geometry, precision, or
payload policy changed.

The baseline backend SHA matches the existing frozen BN256 qualification
baseline and current paired backend. The single candidate MMB object differs
only by `-mcumode`; it is linked privately with the same other backend objects.
All258 candidate kernels report workgroup_processor_mode0 (baseline1).
The exercised bulk compact gate/up/down, native gate/up/down, conversion, and
descriptor kernels retain identical wave32/VGPR/LDS/private/spill metadata.
Thirty-nine unrelated dense/HILO instantiations change register resources;
those are recorded, are not exercised by this fixture, and are not qualified.

The existing frozen mixed384-expert pipeline fixture supplies8192 and16384
rows,48 native expert payloads, and uniform/common-hot/disjoint rosters. Every
run exits normally under GDB; serial-vs-packed and captured-replay numerical
checks are exact. Complete output files are compared bytewise across compiler
modes (three rosters × rows ×5120 F32 values), not only sampled outputs.
Event timing uses five repeats, discards the first two, and reports the median
of the remaining three. Baseline and candidate processes run sequentially;
small differences are not evidence of a reliable improvement.

| Rows | Roster | WGP packed ms | CU packed ms | WGP/CU |
|---|---|---:|---:|---:|
|8192|uniform|245.606|248.503|0.988|
|8192|common hot|344.144|345.464|0.996|
|8192|disjoint|272.902|272.584|1.001|
|16384|uniform|478.761|482.723|0.992|
|16384|common hot|626.913|614.880|1.020|
|16384|disjoint|537.892|546.234|0.985|

Cached rocprof agent metadata reports40CUs/80SIMDs, twoSIMDs/CU,
16maximumwaves/SIMD and64KiBLDS. HIP multiProcessorCount and runtime occupancy
units were not queried. GGML copies that property verbatim into device.nsm;
bulk MMB launches use descriptor/tile counts rather than that nsm field.
These facts do not establish a missing2× occupancy or underlaunch bug.

AMD's [FP16 GEMM article](https://rocm.blogs.amd.com/software-tools-optimization/rdna-fp16-gemm/README.html#cu-mode-and-wgp-mode)
uses CU mode throughout and explicitly does not compare WGP mode. Its FP16
accumulation throughput is not a numerical substitute for this pipeline.
The [HIP CU/WGP documentation](https://rocm.docs.amd.com/projects/HIP/en/latest/how-to/hip_rtc.html#cu-mode-vs-wgp-mode)
explains the scheduling distinction and default WGP compilation. Neither
source establishes that CU mode should be faster for these kernels.

Reproduction (exclusive GPU lease required):

```sh
flock -w600 ~/.cache/ds41-gpu.lock python3 bench/qualify_prefill_cumode.py \
  --build /home/llm-server/ds41-adaptive-runtime/build/server \
  --output /home/llm-server/.cache/ds41-runs/prefill-cumode --run
```

The driver requires the frozen source/backend hashes and records compile/link
commands. The first attempt stopped at an overbroad resource equality check
before GPU work because unrelated dense kernels changed. The completed test
reused that exact private object and accepted only those documented unexercised
resource changes. No second MMB compilation or further GPU variants were run.
