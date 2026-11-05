# BN256 DEFERRED: resource concern, no GPU result

Source checkpoint9e7800e, one approved private BN256 geometry. Main source74938da, single private MMB compile/relink under exclusiveGPUflock. Compilation succeeded. No main source/library mutation. Resource checker then stopped the script before benchmark compilation, model allocation, GPU kernel execution, correctness checks or timings. Session20455 terminal1; lock released and parent immediately notified for user-priority single128K/matched64K baselines. No retries/tuning.

|BIG kernel|candidate VGPR|LDS bytes|private bytes|VGPR spills|
|---|---:|---:|---:|---:|
|compact GU64x256/32x64|256|55,296|24|5|
|compact down64x256/32x64|193|46,080|12|0|
|native GU32x256/16x64|179|46,080|0|0|
|native down64x256/32x64|178|46,080|0|0|

Compact GU introduces real register spills versus the prior qualified BN128 codeobject (253VGPR,55,296B LDS,0private/0spills). The conservative diagnostic resource gate required zero private memory/spills for all new BIG kernels. It is the GU spill result that clearly worsens register behavior. Q2 private12B is not reported as a VGPR spill; prior BN128 Q2 has40Bprivate/0reportedspills, so do not claim down introduced a new spill or universally worsened scratch.

Prior qualified baseline metadata is included for context, extracted from the saved earlier immutable MMB object, not presented as an independently extracted current74938da object: compactdown168VGPR/36,864BLDS/40private; nativeGU152/36,864/0; nativedown102/27,648/0. Candidate manifest contains exact current source/object/library hashes and configured fiveDS41flags.

Outcome: **DEFERRED** pending measured correctness/timing; the initial pre-GPU resource policy stopped the attempt. Small spills alone do not establish that the valid kernel is slower. This is NOT a measured latency regression, proof BN256 cannot help, or correctness failure. Halved A-decode reuse remains offset by doubled B tile traffic and increased live registers/LDS; no performance conclusion beyond the observed compiled resources is justified. User priority ends this investigation for now.

The attempted run script includes later correctness/timing commands for reproducibility of the plan, but those lines DID NOT execute. Its temporary correctness-only fixture change was never compiled and is not retained in maintained source; do not execute the whole script as a current supported runner. Actual baseline16384 and mixed8192 stage results remain in `../prefill-16384-mixed-and-stages-2026-11-04/`.
