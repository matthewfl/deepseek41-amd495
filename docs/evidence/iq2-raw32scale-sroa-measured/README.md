# Raw32 SROA repair properly timed despite one spill: no material gain

Source1c76b46 (generatorc3989a8), priorresource/ISAreceipt8eacad3. Parent explicitlyoverrode no-spilltiminggate forTHIS8B/one-spillcase becauseISA removed thetwoactualATTmeasuredprefetchdrains. Session42285 gdbnormalexit0 underexclusiveflock, samealreadycompiledbinary/no furtherkernelorharnesschanges. Nootherheavywork, power/precision unchanged. Earlierresource-onlyreceiptis superseded regardingwhetherthisimplementationwasnumerically/performance tested.

Mechanism: rawu32scale values, value-onlyCFGstore eliminates sixoptimizedIRprivateallocas; exactF16bits reconstructedonlypostWMMA. Originalbaseline253VGPR/private0; candidate256VGPR/private8B/oneactualVGPRspill, same55,296LDS/wave32/WGP1. Bothbaselineprefetchdrains moveaftercurrentWMMA inactualISA. Timings INCLUDEtheone-spillandraw-wordcost; notpuredependency-latencyisolation.

|GU stage|baseline ms|raw32candidate ms|gain|
|---|---:|---:|---:|
|uniform128routes/expert|2.714680|2.667440|1.0177x|
|hot341–342routes/expert|7.149040|7.203360|0.9925x|

Eightcompactexperts48..55 with maintained8192rowuniform/hotmembership. Native/unselected workexcluded symmetrically; sameencodedbytes, BF16dotoperands/F32accum, productionBF16hiddenedge. Bothfulloutputsfinite/bitwiseequal4,718,592B/12,598,272B;188,743,680 independentCPUdecodedBF16wordchecks pass. ABBAthenBAAB, eachroundmedian7events, finaluppermedianfourrounds. No fullGGMLcapture/journal/full384expertpipeline/modelquality claim. Loglabel early_lookup_GU_ms is the generic privateharness candidatecolumn; thiscase isRAW32SCALE, notearliergridlookupprefetch.

Conclusion: THISrepairedimplementation hasno materialnetGUbenefit afterpropertiming, ratherthanbeingrejectedonmetadata. Itdoesnotestablishthatfalse-dependencylatencyisfree; changedcosts/overlapandone-spillmayoffsetremovedwaits. No furtherkernelvariant/fullpipeline/ATTpasswasrunbecausematerialgaingatewasnotmet. No productionintegration; alljobs terminal/GPUlockreleased. Source/objects/copiedpairedlibraries unchangedfromresourcequalifiedbuild, hashesadjacent.
