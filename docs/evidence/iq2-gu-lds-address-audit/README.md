# Baseline compact GU LDS address audit

Read-only source/ISA analysis; no GPU run or kernel change. Scope BM128/BN128/WTM32/WTN64, K5120, full128-query expert tile. The PRELOADED25.8TF/s versus register-only43.5TF/s gap does not by itself identify bank conflicts.

## Actual fragment addresses

[Pitch definition](../../../runtime/deps/llama.cpp/ggml/src/ggml-cuda/mmb.cu#L16):72BF16/row=144bytes. [Wave mapping](../../../runtime/deps/llama.cpp/ggml/src/ggml-cuda/mmb.cu#L503):8waves, `wm=wave%4`, `wn=wave/4`. [Fragment loads](../../../runtime/deps/llama.cpp/ggml/src/ggml-cuda/mmb.cu#L647) use `r=lane&15`, A rows `wm*32+i*16+r`, B rows `wn*64+j*16+r`, K offsets0/16/32/48.

Each16-BF16 operand fragment is **two b128 instructions**, at half offsets0 and8, not one. Baseline retained PRELOADED ISA confirms `ds_load_b128` pairs at0x549788/549790,0x5497a0/5497ac, etc. Sources: `~/.cache/ds41-runs/iq2-gu-ablation/mode1-isa.txt`; counter/resource receipts in the sibling GU-ablation evidence.

For bank count B and dword within each b128 packet w=0..3:

`bank=(36*row+kk/2+packet_half_offset/2+w) mod B`.

Offsets i/j*16rows add576dwords; Ag/Au/B allocation bases and those tile offsets are multiples of64dwords. Thus they rotate neither candidate bank mapping. Lanes16..31 repeat lanes0..15's **same addresses**, which is distinct from different-address aliases; whether/how these duplicate reads broadcast depends target DS service rules.

## Two conditional hardware interpretations

If a wave sees64four-byte banks, row0..15 b128 start banks are:

`0,36,8,44,16,52,24,60,32,4,40,12,48,20,56,28`.

These are16distinct four-bank groups, covering all64banks once. No different-row collision appears in that model for either packet. The second packet shifts all banks by4.

If a wave request is serviced by32banks, row r and r+8 alias banks while differing by1152bytes. Whether this causes serialized service depends which lanes share one b128 service phase; whole-wave bank histograms alone overstate conflicts. The duplicate lanes r/r+16 still address identical locations.

The [official HIP hardware description](https://rocm.docs.amd.com/projects/HIP/en/docs-7.2.0/understand/hardware_implementation.html) lists RDNA-family64banks, but does not establish the exact gfx1151 per-CU versus per-WGP DS service partition used here. WGP128KiB capacity/two64KiB CU organization alone cannot resolve that. The [AMD CK bank-conflict article](https://rocm.blogs.amd.com/software-tools-optimization/lds-bank-conflict/README.html) gives b128 phase groups explicitly in an MI/CDNA context; those groups must not be silently imported as gfx1151 proof. Consequently this audit establishes neither a definite conflict nor a definite absence of target conflicts.

## Volume and required measurements

At each K16 step,2 gate+2 up+4 B fragments/wave require16 b128 wave instructions:8192requested lane-bytes/wave. Duplicate lane halves reduce distinct addressed bytes to4096 before any cross-wave reuse. Four steps×80stages×8waves gives20MiB requested operand-read bytes/CTA (10MiB distinct per-instruction addresses). Full useful GU arithmetic is335,544,320FLOP/CTA:16FLOP/requested LDS-read byte. Staging writes add49,152bytes/stage×80=3.75MiB/CTA. These are implementation traffic counts, not measured physical bank transactions or universal LDS bandwidth ceilings. PRELOADED skips ongoing staging and still performs operand LDS loads.

Request target-supported `SQC_LDS_BANK_CONFLICT`, `SQC_LDS_IDX_ACTIVE`, `SQ_INSTS_LDS`/`SQ_INSTS_WAVE32_LDS`, `SQ_WAIT_INST_LDS`, and average in-flight/latency via `SQ_INST_LEVEL_LDS` with its documented accumulator pairing. Names/descriptions exist in installed SDK gfx11 basic counter schema; exact gfx1151 support and formulas must be checked in the active profiler. Normalize the same dispatch/work, distinguish issue wait from data-return wait, and correlate ATT LDS wait PCs. A high waitcnt cost alone cannot distinguish bank conflicts, mandatory service volume, dependent scheduling or competing waves. No padding or geometry sweep follows from this source audit.
