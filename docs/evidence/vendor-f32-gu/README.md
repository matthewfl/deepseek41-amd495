# Vendor F32-output GU coverage audit

The earlier expanded-hot-expert rejection (`iq2-bf16-gu-control`) calls custom `mmb_routed_glu_kernel<128,128,32,64,2,true>` in `bench/iq2_bf16_gu_control.inc`, not rocBLAS/hipBLASLt. It tests eight synthetic experts, Q128 and Q341–342, with 377,487,360 B expanded GU weights. Expansion-excluded BF16 GU is 26–29% slower. This closes that loader/kernel, not every BF16 GEMM engine.

`vendor_dense_probe.cpp` and `prefill_bf16_lt{,_all_algos}.cu` use BF16 C/D despite F32 compute. AMD stage8 also writes BF16. None qualifies F32 gate/up before the original SwiGLU and BF16 hidden edge. No Triton/AITER F32-output expert test was located. The indexer scalar F32-output path is a different M4096/K1280 geometry.

Bounded missing control: M2304/K5120/N256,512,1024; BF16 A/B, F32 C/D, two gate/up GEMMs, original F32 SwiGLU then BF16 rounding. Charge IQ2 expansion and activation gather separately and together. Expanded GU is 47,185,920 B/expert; compact is 6,082,560 B. Different vendor accumulation order requires numerical qualification; equal storage precision does not imply bitwise equality.

## First F32-output support qualification

Compile56523 and GDB63603 terminal0 under exclusive shared GPU/build flock. Deterministic unique one-expert IQ2 weights (finite F16 scales), D5120/H2304. All23,592,960 GPU-decoded BF16 words match canonical CPU IQ2 dequantization+BF16 rounding. CPU gathers match nontrivial IDs. Expanded G/U owner47,185,920B, compact6,082,560B, bounded256MiB vendor workspace. No persistent model mirror. Sixteen heuristic slots requested; nine returned for each shape. Best returned index4. RawF32 results fully finite, NMSE~4.8e-12 versus default rocBLAS; maxabs<=3.58e-6, not bitexact. Default rocBLAS64FP64sample NMSE1.2–1.6e-13. Original F32 `g/(1+expf(-g))*u` is rounded once to BF16 hidden; no BF16 vendor output shortcut.

|N|Lt G/U+SwiGLU ms (two ABBA windows)|GPU decode+gather+G/U+SwiGLU ms|useful TF/s incl SwiGLU|
|---|---|---|---|
|256|see raw log|see raw log|see raw log|
|512|1.490,1.482|2.403,2.377|16.21–16.31|
|1024|2.884,2.824|3.738,3.768|16.76–17.11|

Each window is median7 events, after warmup; this is short support qualification, not sustained hardware ceiling. Timing charges GPU expansion of both weights and activation gather every total invocation, and two GEMMs plus SwiGLU once. Allocations/setup/CPU checks/algorithm selection excluded. No down/combine/current compact same-input comparison yet: these data establish fast F32-output vendor support, NOT a routed FFN win. Default rocBLAS is scalar~2.3–2.4TF/s and is not the optimization baseline. Full BF16-hidden comparison and matched compact control are the next gate.
