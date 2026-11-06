# Index-query vendor F32-output control

Sessions17349 GDB and35476 SDK trace terminal0, shared exclusive flock. Deterministic BF16 A/B, F32 C/D, F32 accumulation; M4096,K1280,N1023/2048, TN contiguous leading dimensions1280/1280/4096. Same hipMalloc backing. No BF16 output shortcut, TF32 inputs or conversion exclusions disguised as wholegraph timing. Both baseline and Lt consume the same BF16 buffers; serving MXFP8 decode/F32→BF16 activation conversions remain outside this GEMM-only control.

Nine supported heuristic candidates returned from a bounded16 request. Best index4 uses0workspace. N1023 baseline3.368–4.366ms vsLt0.5463–0.5466; N2048 baseline6.777–6.865 vsLt1.1437–1.1452. Four ABBA windows target150ms each; initial baseline warming is visible and not hidden. Full4,190,208/8,388,608 F32 values finite, NMSE~1.01e-16/maxabs5.96e-8 relative scalar baseline; not bitexact. Independent64FP64 dyadic spots/case match scalar exactly. This is fixture numerical qualification, not model-quality proof.

Trace confirms current scalar FMA symbol and chosen Lt MT96x96x32 MI16x16x1 ISA1151 symbol. Installed pinned library codeobject is unbundled offline and selected exported-kernel range contains81 static `v_wmma_f32_16x16x16_bf16` instructions. `isa-origin.json` records source/hash/range; range includes local assembly labels through end of final exported kernel. This proves BF16WMMA/F32accumulator provenance, not TF32 or scalar F32 substitution.

Old full128K profile exact scalar symbol has796calls/6.58219s. Even6× kernel gain saves only~5.5s there; do not multiply to all dense work or call this a1000TPS strategy.

Narrow integration proposal: only gfx1151, MXFP8 conversion branch with explicitF32 result, contiguous rank2 weight4096×1280, activationK1280, full-row/ldc4096, N1023 or2048 initially; use existing context Lt handle/current stream, workspace0 supported algorithm cached perN, preserve all conversions and F32 output. Reject unsupported descriptors to originalGemmEx. No broad F32 override. ActualGGML full-graph/oracle plus allocation proof and model quality remain gates before production. No backend changes made by this receipt.
