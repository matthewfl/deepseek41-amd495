# WGP occupancy audit: theoretical resource bounds, not measured residency

Retained compact BIG GU object:253VGPR,55,296B LDS,256threads/wave32,
workgroup_processor_mode1, private0. Candidate source requests61,440B LDS;
its VGPR count remains uncompiled/unqualified.

Local read-only KFD node1: gfx_target_version110501,80SIMDs,2SIMDs/CU,
16wave slots/SIMD,64KiB LDS/CU. Therefore40CUs/20WGPs,4SIMDs/WGP.
The64KiB value is perCU, not the entire WGP allocation capacity.

[AMD RDNA3 ISA](https://docs.amd.com/api/khub/documents/UkT_UPQL21KfKAMUBFnZTw/content),
sections1.2.2.1,2.3,3.3.2.1,3.3.4:128KiB LDS/WGP, at most64KiB perworkgroup;
LDS allocations use1024B units; WGP waves may span allfourSIMDs. Devices with
1536VGPR/SIMD allocate wave32 registers in24-register groups. Consequently
55,296B=54KiB and61,440B=60KiB each permit two whole workgroups perWGP byLDS.
The claim that55KiB allows only one workgroup perWGP confuses CU andWGP scope.

The [AMD-authored gfx1151 kernel correction](https://lists.ubuntu.com/archives/kernel-team/2026-January/165208.html)
identifies1.5x physicalVGPR/SIMD and raises savedVGPR storage to0x60000B/CU.
With two SIMD32/CU this gives1536 lane-wide VGPR/SIMD.253 rounds264;
floor(1536/264)=5waves/SIMD. Two256-thread groups distribute16waves/WGP,
average4/SIMD, fitting this register budget. LDS limits steady whole-group
residency to fourwaves/SIMD (25% of16), assuming balanceddistribution andno
additionaldispatch/resource constraints. Actual occupancy counters were not
collected here. Candidate preserves this LDS ceiling if its compiled registers
still fit fourwaves/SIMD; increasedregisters/spills could hurt further.

Useful sufficient thresholds for256-thread groups in WGP mode:

| Whole groups/WGP | Average waves/SIMD | LDS/group ceiling | Allocated VGPR/wave ceiling |
|---:|---:|---:|---:|
|2|4|64KiB|384 (architectural shader cap is tighter)|
|3|6|42KiB|256, or240 after24-register rounding|
|4|8|32KiB|192|
|8|16|16KiB|96|

Thus two groups do NOT require<=32KiB/<=128VGPR. Four groups require<=32KiB
and<=192 allocatedVGPR. Cutting either resource alone cannot achieve it.
Higher occupancy only offers more latency hiding; it does not proportionally
multiply throughput. [AMD occupancy guidance](https://gpuopen.com/learn/occupancy-explained/)
explicitly distinguishes theoretical residency, measured waves and utilization.

Raw register-only BF16 probe uses73VGPR→96allocated, noLDS,128-thread groups.
Registers permit16waves/SIMD, but the actual160-block grid has only640waves:
8waves/SIMD averaged over80SIMDs (50% slot occupancy before ramp/tail), NOT a
measured100%occupancy run. Its45TF/s shows issue can be high at this modest grid;
it does not establish that doubling FFN occupancy yields2x or explains the
entire5TF/s versus45TF/s gap. Codec, useful/padded arithmetic, barrier waits,
cache behavior and matrix-feed schedule remain separate factors.
