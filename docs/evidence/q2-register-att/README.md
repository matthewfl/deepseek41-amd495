# Corrected Q2 actual-roster ATT preparation (source only)

`bench/prepare_q2_register_att.py` asserts the frozen raw-packet source and qualified ATT host hashes, preserves the complete device prefix and all device declarations in the host, and replaces only the host diagnostic branch. It never builds or executes a compiler, profiler or GPU process. Generated artifacts: `~/.cache/ds41-runs/actual-q2-register-att` (compile/link/trace argument arrays, host/source and receipt).

All original representation/inverse/full hidden/final correctness checks run before the hook. The target reuses their hidden buffer, exact corrected `q2_register_down<128,64>` specialization/call and original down weights. Expert29 has2778 queries:427descriptor capacity,22valid descriptors,40Mtiles,880real/17080grid CTAs. Filtered invalid slots remain UINT32_MAX. SMALL does not apply to this expert. Two full BIG calls precede the hook (baseline and candidate correctness), then warm target ordinal3 and selected target ordinal4. The regex selects this exact specialization, excluding SMALL; actual kernel CSV must confirm ordinal and geometry rather than assuming a historical global dispatch ID.

Enable only `DS41_Q2_ATT=1`; retain the qualified private ATT/AQL provider environment. The hook returns before timing loops. Compile/link retain frozen AoSoA dependencies. Before ANY profiling, extract codeobject with ROCm LLVM tools: require complete device `.text` byte identity AND all kernel metadata identity against raw-packets-source/gfx1151.hsaco. Q2 BIG is169VGPR/36864B LDS/private0/scratch0. Abort on mismatch; source identity alone is insufficient. No build, identity gate or execution has been performed for this artifact.

The single selected trace should locate instruction latency/stalls at packet-load/scale-byte assembly waits before current WMMA, codec/BF16 conversion, operand LDS/barriers, WMMA dependencies and stores. It is a discriminator for residual84ms down cost after scratch removal, not a fix or throughput claim. Decoder wave aggregates are not additive wall-time fractions. No new geometry, arithmetic, activation precision, power or expert policy is introduced.

Reproduce preparation:

```
python3 bench/prepare_q2_register_att.py \
 --raw ~/.cache/ds41-runs/actual-iq2-bf16table-raw-packets-source \
 --qualified-att ~/.cache/ds41-runs/actual-iq2-raw-packets-att \
 --output ~/.cache/ds41-runs/actual-q2-register-att
```

## Offline compile53076 identity gate

PASS: full device `.text`4,968,304B SHA2568c4bc30d2c7e49a4f6b6e68616fba3fc7de317aec30611f69280881abbe0d98a matches frozen raw candidate, and all AMD kernel metadata records are byte-identical. Exact corrected Q2 BIG169VGPR/42SGPR/36,864B LDS/private0/spills0. `ldd` resolves every dependency, including frozen AoSoA ggml HIP/base. Receipt records binary/object/codeobject hashes and resolution. ROCm LLVM extraction only; no GPU execution.

## Actual capture31560: corrected BIG selected dispatch189

Offline integrity PASS. Captured codeobject1 complete `.text` SHA8c4bc30d... and ALL kernel metadata match the frozen raw candidate. The exact `_Z16q2_register_downILi128ELi64EE...` symbol has169VGPR/42SGPR/36864B LDS/private0/spills0. SDK trace separately reports224VGPR/128SGPR,36864LDS,scratch0; retain that discrepancy rather than treating169 as an allocation/occupancy measurement. This is not the original mmb_routed symbol in another object.

Matching BIG dispatches175/183/188/189 establish selected ordinal4. GridX10240 is workitems: /256threads gives40Mtiles; Y427 descriptors, full17080CTAs,880valid for expert29. Hook confirmsQ2778, all full hidden113246208/final41943040 words bitexact before capture. Selected dispatch duration3.14108ms is filtered-expert instrumented timing, NOT full84ms down or uninstrumented performance.

SE0/CU1/SIMD0 wave files contain3068 zero-WMMA descriptor exits and84 waves with1152 WMMA each (96768 total). Derivation: K2304/16=144K16 stages; WTM32 gives2Mfragments and WTN64 gives4Nfragments, so144×2×4=1152 per fully active wave. No sampled intermediate-fragment population occurs here. This sample is not all880validCTAs or all hardware.

Largest decoder Stall sites:

|PC|Instruction|Hits|Latency|Stall|
|---|---|---:|---:|---:|
|0x54ae8c|s_waitcnt vmcnt(2)|2940|1245120|1242180|
|0x54b038|s_waitcnt vmcnt(2)|2940|1178759|1175819|
|0x54af18|s_waitcnt vmcnt(2)|2940|1153700|1150760|
|0x54afac|s_waitcnt vmcnt(2)|2940|1143607|1140667|
|0x54b744|s_waitcnt lgkmcnt(0)|3024|569735|566711|
|0x54b860|s_waitcnt lgkmcnt(0)|3024|335987|332963|
|0x54b97c|s_waitcnt lgkmcnt(0)|3024|265098|262074|

Each leading vmcnt site immediately follows two global_load_u8 scale-byte loads plus q/dm dword loads; immediately afterward v_lshl_or_b32 assembles those bytes. These are the repeating NEXT-packet preparation sites before current WMMA, with84×35=2940 hits (36K64 slices,35prefetches). Thus the proposed pre-matrix packet-assembly wait is actually observed, rather than inferred from source. The lgkm sites sit after operand ds_load_b128 and before WMMA (3024=84×36). Individual WMMA dependency sites also have substantial stall, e.g0x54b8c4 hits3024,latency223464,stall220440; codec/WMMA costs have not disappeared. The four leading sites are not post-matrix codec or epilogue stores.

This supports investigating whether scale-byte packet assembly can be deferred until after current matrix work, without changing exact decode/BF16 semantics or creating scratch. It does NOT prove removable4.7M device cycles or a global idle fraction: decoder aggregates span overlapping observed waves, barriers/latencies are not additive wall time, and this selected expert excludes SMALL. No fix or speedup is qualified. Current scratch-free full down84.2759ms and routed FFN237.9048ms remain the uninstrumented evidence. No additional GPU/build was performed for this analysis.
