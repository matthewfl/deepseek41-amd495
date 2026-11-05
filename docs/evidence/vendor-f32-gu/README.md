# Vendor F32-output GU coverage audit

The earlier expanded-hot-expert rejection (`iq2-bf16-gu-control`) calls custom `mmb_routed_glu_kernel<128,128,32,64,2,true>` in `bench/iq2_bf16_gu_control.inc`, not rocBLAS/hipBLASLt. It tests eight synthetic experts, Q128 and Q341–342, with 377,487,360 B expanded GU weights. Expansion-excluded BF16 GU is 26–29% slower. This closes that loader/kernel, not every BF16 GEMM engine.

`vendor_dense_probe.cpp` and `prefill_bf16_lt{,_all_algos}.cu` use BF16 C/D despite F32 compute. AMD stage8 also writes BF16. None qualifies F32 gate/up before the original SwiGLU and BF16 hidden edge. No Triton/AITER F32-output expert test was located. The indexer scalar F32-output path is a different M4096/K1280 geometry.

Bounded missing control: M2304/K5120/N256,512,1024; BF16 A/B, F32 C/D, two gate/up GEMMs, original F32 SwiGLU then BF16 rounding. Charge IQ2 expansion and activation gather separately and together. Expanded GU is 47,185,920 B/expert; compact is 6,082,560 B. Different vendor accumulation order requires numerical qualification; equal storage precision does not imply bitwise equality.
