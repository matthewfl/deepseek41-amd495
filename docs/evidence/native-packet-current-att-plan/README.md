# Current native FP4 GU: source gate and bounded Q1024 ATT plan

Latest completed full profile: nativeGU67.563083s/1305calls, nativeDown35.486191s/1305, nativehidden5.566337s/1305. Compact GU193.433s/down107.747s are separate workloads/route mixes, not a matched codec comparison. No new kernel, geometry, precision or production change is prepared here.

Actual BIG GU symbol `<128,32,32>` means BN128/WTM32/WTN32; BM is64 fixed inside `mmb-ds41-bulk.cuh`. Current guarded packet loader is164logicalVGPR/36,864LDS/private0; SMALL102/27,648, downBIG115/27,648, downSMALL85/18,432, all zero private/spills. Do not confuse template128 with BM128 or use SDK allocated VGPR as logical compiler counts.

The only complete current-named nativeATT (`native-gu-current-att`) is **prepacket**,152VGPR. It proved raw-code/scale→levels→BF16 decode dependencies,36.343otherVALU/WMMA over148fullwaves×2560WMMA, but that count and those PCs are not current packetized evidence. Packet integration removed duplicated byte reads/LDSstores and improved fullFFN7.7–16.8% across tested rosters; no postpacket nativeATT was found. Vendor hot-control is current-packetized but negative including expansion/gather, and its embedded kernels are not the frozen runtime DSO. Do not repeat it.

## BM64 versus prior BM128: actual source budget, not a variant proposal

|BIG GU|Current native BM64|Prior BM128 candidate|
|---|---:|---:|
|Tile BM/BN/WTM/WTN|64/128/32/32|128/128/32/64|
|TM/TN|2/2|2/4|
|G+U accumulator words/thread|64|128|
|Nominal operand words/thread|48|48 with SHORT_A branch|
|Native BF16 LDS bytes|36,864|55,296|
|Fulltile WMMA/wave/K64|32|64|
|Fulltile fragment LDS b128 loads/WMMA|1.5|1.0|
|M2304 tiles per N128|36|18|

BM128 can reduce fragment-load instructions per matrix instruction and repeated input fetches across Mtiles. It does **not** halve decoded weight work per useful dot: each larger tile decodes twice the G/U rows. For one full N128 tile across M2304, repeated activation payload is36×1,310,720B=47,185,920B versus18×=23,592,960B before cache; these are source-issued payloads, not physicalDDR. Weight source bytes and useful issued dots across all Mtiles remain equal. Tail arithmetic rounds active N to16token fragments, not BN128.

Prior `prefill-native-big-2026-11-04` tested BM128 **before packet loader**:217VGPR/55,296LDS versus152/36,864; fullFFN gains only2.7%uniform/4.9%hot and3.9%worse disjoint. No postpacket BM128 measurement was found. This does not establish its new resource cost or justify a fresh blind geometry test. Current source delivers native weight decode in `store_lds` after matrix, while B uses register prefetch; packetization changes request granularity, not that phase placement. Current actual-body ATT is the correct next gate.

## Host-only diagnostic and exact plan

`bench/prefill_ffn_four_chunks.cpp` gains only opt-in `DS41_FFN_NATIVE_ATT_Q1024=1`. It requires Native1 and8192total tokens. Scenario0 gives expert0 one r0 route for every eighth global token (=1024routes); all other routes map deterministically into nonzero experts with existing per-token uniqueness checks. Other scenarios and knoboff routing are unchanged. Original six official expert0 code/scale payloads are loaded through the maintained path;383compact controls remain the established synthetic distinct payloads. No captured active-version/quality claim is made. Native GU/down/input+hidden quantization/allocation/routing remain the **real current GGML backend**.

Prepared plan at `~/.cache/ds41-runs/native-packet-current1024-att/plan.json` records exact host-only hipcc command against immutable ring-run DSOs, environment, GDB command and one ATT argv. `bench/prepare_native_packet_current_att.py` generates it without hardware access. No kernel source is included in this host TU; no HIP backend rebuild occurs.

After the other agent's authoritative window release, execute under shared flock: bounded host compile, GDB knoboff then knobon (samebinary, existing fullsplit/packed/replay correctness checks), then SDK7.14 ATT exact BIG regex iteration5, CU1/SIMD0/SE0/64MiB. No selected-region gates: prior mixed-region64MiB cutoffs/timeout must not be repeated. First four matching nativeBIG calls are split members; fifth expected packed correctness call has1024native routes. Verify ordinal from CSV/source, never label it a warm steady timing marker. Profiled times are not performance evidence.

Required capture gates: ldd/module/hash resolves frozen ringDSO, captured codeobject/fulltext and metadata identity to its real MMB bundle (enumerate all embedded bundles), exact164logicalVGPR/private0 packetized body, no truncation/unknownPC, entry/end/stitched complete waves. Real expert0 has8Ntiles×36Mtiles=288realCTAs; descriptor capacity may launch many sentinels, so do not invent full grid dimensions from288. Nativefullwaves must execute2560WMMA each (320K16×TM2×TN2×GU2); report sentinel0 separately, exclude incomplete waves rather than combining their stats. All sampled real waves are the single native expert; its full Q1024 tail is a multiple128, no partial-N nativefragment should masquerade as fullwave.

Attribute current packet/scale completion, levels/decode/BF16 rounds, B/operand LDS and WMMA/barrier/control independently. Do not reassign old36.343 decoder count or add sampled stalls into wall fractions. Only a new dominant measured mechanism warrants a kernel proposal; neither BM128 nor vendor retests are authorized by this plan. NativeGU itself is67.56s, so even ideal halving saves only33.78s before overlap, nowhere near the remaining1000TPS gap.
