# Native canonical FP4 packet loader control

This distinct candidate retains ORIGINAL eight-magnitude F32 table and all nativeQAT/rounding/routing. Only native mmb_load_native_fp4_tile mapping changes: lane%8 selects eight consecutive values, aligned uint32 loads their four canonicalFP4bytes, one original per32E8M0scale serves the packet (packet8 nevercrosses32), original scalar value/rounding creates four exactBF16pairs, one uint4store writes16B into LDS. No new weight representation/cache/precision, geometry, register-prefetch or bitformula. Original bits-only control remains closed.

D5120/H2304 rowweightstridesK/2 are4Baligned, K64starts+packet4Baligned. LDSstride72half=144B is16Baligned; column8packets are16Baligned. Invalidrows writezero withoutreadingweights/scales. CPUoracle8,814,592words covers all16codes×256scales×8positions, K2304/5120,BM64/128,allK64stages,validrows0/1/37/64/97/128 andLDS padding/canaries exact. No mask changes or paddedfakeQ.

Compile29598 normal0 underflock-w300/180s. ActualISA shows flat_load_b32+flat_load_d16_u8scale instead of per-valuebytepairs; weightLDSstore ds_store_b128. Source/CFG group8value requests16→2rawVMEMoperations and8→1LDSstores, not an8×bandwidth/speedup promise: levels lookup/arithmetic remains. NativeBIGGU159VGPR vs152, SMALL97vs90; downBIG111vs102, SMALL81vs70; LDSunchanged36864/27648(GU),27648/18432(down), private/spills/scratch0. BIGstatic32WMMA unchanged. Occupancy not independently measured; no occupancyclaim from registercount.

Independent complete-native ATT baseline148waves×2560=378880WMMA includes13,769,624OTHER_VALU(36.343/WMMA),1,194,804VMEMloads(3.154/WMMA),569504LDSloads,428608LDSstores,1660264waitentries and5475408SALU/control entries. These are decoded instruction entries, not instructionissue/cycles/utilization; dualVALUentries caveat. Sixpartialwaves excluded. Removing onlylevelslookup did not remove this large decode/control/load population; packetloader targets rawload/store duplication separately. Full pipeline test and timing below determines usefulness.

## Whole routed FFN ABBA: positive all tested rosters

Session52659 terminal0, allfour GDBinferiors normal, all3rosterinternal andgraphreplayexact. Eachfull503316480B outputdumpSHA73837d4ba19ba6084ffb732a1287e98a194d4af4c31f7dba3d8b56c719bd2c96 equalsbaseline. Existingpipelinefrozen executable/currentd39802f runtime baseline,5alternating split/packed samples/process (first2discarded median3), processorderABBA, nootherheavyworkunderexclusiveflock/90s. Official48canonicalnativeparts unchanged; all384expertroster/precision/routing/activationunchanged.

|Roster|Baseline processmedians ms|Candidate processmedians ms|Meanbaseline/candidate|
|---|---|---|---:|
|uniform|231.142,247.268|219.731,219.808|1.0884x|
|commonhot|327.457,324.334|276.191,281.889|1.1679x|
|disjoint96|260.532,245.459|232.902,237.039|1.0767x|

WholeFFN includespacking/descriptors/nativeQAT/GU/down/combine/scatter, notmerelynativeGU. Widebaselineclockdriftretained; candidatebeatsbothbaselineprocessesineachroster. No fullmodelTPSclaim. Uniform BIGnativeGU/down functional; hotgroup56..342 includesnativeSMALLGU/down aswell; disjointsamecanonicalpayloadsdifferentownership. Nativeprojectiondown2 andallG/Uscales aretestedbyfullfinalexacthash. Nativeprojection0/1standalone(split-onlyunusedprofile) notseparatelyGPUqualified.

Productionpatch usesexactpacketbody onlyK5120/2304,rows>=BM,weight4B/LDS16Baligned+compatibleLDSstride; retainsoriginalscalarfallback forotherK,partialMrows/misalignment. Thus unqualifiedgenerictails/shapesdonotgainnewdispatch. GuardedproductionTU compile/resourcecheck remainsnecessaryaftermerge (benchcandidatewaspacketbodywithoutguard); nofullmodelstarted. CPUalltailmappingproofalreadycoversalgorithm, fallbackremainsconservative. No bitformula integration.

## Guarded production integration build10369

Rootproductionbuild10369 terminal0; copiedimmutableproductionobject/fourlibraries beforeinspection/run. ExactguardedcompilednativeGU BIG164VGPR/SMALL102 versusunguarded159/97; downBIG115/SMALL85 versus111/81. LDSunchanged36864/27648GU,27648/18432down; allprivate/spills0 andactualscratch0. Packetflat_load_b32/scalebyte andvectorLDSstoresconfirmed;32staticBIGWMMA. Guard/fallbackadds4–5logicalVGPR, so unguardedperformanceisNOTsilentlyassignedtointegratedbinary. No occupancyclaim.

OneintegratedGDBsession1276 normal0 underflock-w300/timeout90. Existingthree-rosterinternal/replayoraclesexact andfull503316480BdumpSHA73837d4ba19ba6084ffb732a1287e98a194d4af4c31f7dba3d8b56c719bd2c96 unchanged. AllfourGGMLlibrarieslddresolveintegrated-runtimefrozencopies; hashes/source/object inreceipt. This is a correctness/rebuildgate, notnewABBAperformance. No extraGPUrun/fullmodelload.
