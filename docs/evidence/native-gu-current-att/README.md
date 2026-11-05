# Native GU ATT recovery and final narrow capture

First selected-regions attempt returned124 during decoding: six64MiB region traces covered mixed kernels and cutoff before nativeGU in uniformpacked region2. CodeObj2 (NOT3) is the exact native symbol0x523700..0x529df8. Regions1–4 have no nativeBIG code; region5 (scenario2 split, NOTuniformpacked) yielded60demonstrablycomplete native waves×2560WMMA and6unproven. No uniformpacked native attribution is recoverable from that attempt; do not use mixed statistics. Original driver numerical oracles passed despite decoder timeout.

One explicitly authorized corrected capture removed BOTH selected-regions options, exact kernelregex+iteration5 retained, current frozen libraries,64MiB,SE0/CU1/SIMD0, flock-w60/timeout120. Session1202 normal0; GPU released. Decoder warned64MiB cutoff. Exactly one native symbol is decoded. Dispatch83 is fifth matching BIG invocation, grid9216workitems/256=36Mtiles×769descriptorcapacity. It is initial scenario0 packed correctness execution BEFORE timing markers; source executes four split members then packed. Do not mislabel it marker-contained or a cold/steady performance sample. Later timeduniform marker uses dispatch353. Full driver oracles/replays remain exact.

Complete-wave qualification requires ONLY PCs in exact CodeObj2 native range, firstinstruction exactsymbolentry and lastinstruction s_endpgm.148waves qualify,6excluded as notdemonstrablycomplete. Each qualifiedwave has2560WMMA: K5120/16×TM2×TN2×GU2=320×2×2×2. Aggregate378880WMMA. Partialwave stats never enter the committed complete-only top-sites table. No global/devicewide coverage claim.

Captured CodeObj2 COMPLETE text and ALL AMD metadata are byte-identical to embeddedbundle43 extracted from the current full128K runtime HIP library (text SHAd0fc9ae51824aa1dfaabfd2eff273823e21e3bdd019de0d9ddc9610d82eb8986). Extraction must enumerate alloffloadbundles: unbundling concatenated fatbin once returns first small unrelatedTU and is insufficient. Native152VGPR/36,864LDS/private0 versus SDK224VGPR field; no occupancy arithmetic from discrepancy.

Complete-only leading decoder Stall sites:

|PC|Hits|Stall|Meaning|
|---|---:|---:|---|
|0x524b2c|187072|19245015|packed code/scale completion before gate nibbledecode|
|0x524f50|187072|18264808|same updecode|
|0x524b90|187072|7559694|gate levels-table result completion before signedlevel×scale|
|0x524f74|187072|7396170|up scale/table dependent completion|
|0x524b50|187072|7017105|gate scale/table dependent completion|
|0x524fb4|187072|5938984|up levels-table result completion|
|0x524be0|11840|3175542|LDSoperand load→WMMA wait|

Gate/up rawcode flat_load_u8 into v77 precedes scale flat_load_u8 into v74, then vmcnt1/lgkm1, nibbleextract, dependent global_load_b32 from eight-F32 levels table, exponent handling and finalvmcnt0. The repeated decode sites execute148×79prefetchedK64stages×16values/thread=187072times; operand sites148×80=11840. Native weight loading/decoding occurs after current matrix work in store_lds, unlike B's register-prefetch. This supports native packet-pipeline investigation; it does not imply sumofStall is removable walltime/globalidle. WMMA dependency costs remain.

Bounded prototype recommendation (NOTimplemented): only native -4 branch, prefetch next K64 raw FP4code+two per32E8M0scales perrow in load_regs, preserving canonical sixpointer ownership; consume/decode into LDS after currentMMA, same arithmetic/rounding/exceptional scales. First compiled ISA gate must prove rawloads really precede matrix and lack prematureconsumerwaits, zero scratch, report measured VGPR/LDS/occupancy (baseline152VGPR/36KiB). Do not promise occupancy retained from source budget. Dependent levels lookup remains a separate measured cost; rawprefetch alone may not cure it. Full nativehidden/final bitwise oracle and matched wholeFFN timing required before integration; compactprefetch precedent prevents assumingwin. NoBM128/split/expandedBF16 retest. No more captures authorized by this report.
