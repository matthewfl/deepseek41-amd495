# Qualified single-query ATT, no tuning

Session40701 normal0, same qualified matched binary and full.text identity. Baseline dispatch4 QK256waves×128WMMA, dispatch6 PV203×160; direct consumer dispatch7 has104completewaves×640WMMA (exact40stages, no union amplification). All decoded/stitched/endpgm checks pass. Each direct wave has120commonbarriers. SelectedCU1/SIMD0/SE0/64MiB; observed max residence QK7/PV7/fused8, **not** a CTA/whole-device occupancy conclusion.

Steady direct-consumer leaders are rawpacket wait0x8e2c1157.8 sampled stall/hit and selected-ID wait0x8d84318.9; fragment-LDS wait0x8ff8164.9; publication LGKM drain0x8cec122.3. First seed wait0x88885151/hit occurs once/wave and is not repeated stage work. Old-layout union posttranspose1712/hit is not a matched single-cause comparison: ownership and grouping both changed. No bank/DDR/wallfraction assertion.

Trace warm consumer medians3.906/3.654ms low/high are perturbed and not the performance evidence; unprofiled matched1.612/1.616× remains authoritative. No union builder dispatch exists. Remaining request/ID dependencies are visible but no further prefetch/tile variant is authorized by this receipt; narrow actualGGML integration is the next gate.
