# Exact early IQ2 lookup with unchanged register resources: rejected

Sourcebff4d94 follows the singlemechanistic refinement to source431587b: retain originalhalfscale, pack signbits into gridbytebit7 andfour-bit scalenibble into bit6 of the firstfourgridbytes. store_lds reconstructsnibble, explicitlymasks magnitude&63, then evaluatesthe originalF32d arithmetic/multiply/sign/BF16rounding. Same originalencodedweights, geometry, barriers, ascendingK16WMMA. No expandedweightcache or changedprecision.

Bothbaseline48/candidate148:253logicalVGPR,55,296BLDS,private0/spills0,256threads/wave32/WGP1. ISA nextgrid/signload53f848..53fb40 precedesWMMA5402c4; originalpacket's secondlookups occurredafterWMMA. Thus code motion and equalresourceclass are established. CPU exhaustive payloadbijection covers256grids*128signcodes*16nibbles=524288combinations/4194304bytes; everymagnitude/sign/nibblerecovers exactly andhalfscale isunchanged. GPUfixtureindependently CPUchecks188,743,680 decodedBF16words; fullproductionBF16hiddenGUoutputs finite/bitwiseequal4,718,592B uniform and12,598,272B hot.

Eightcompactexperts48..55 of actual8192uniform/hot syntheticroster (128 or341–342routes/expert), deterministicuniquepayloads. Native/unselected experts excluded symmetrically. Samebinary original/candidate ABBAthenBAAB, eachround median7events, finaluppermedianoffourrounds. No mainlibrary/powerchange, no heavyworkoverlap. These are GUstagecontrols, not fullGGMLmixedpipeline/capture/journal/modelquality qualifications.

|GU stage|baseline ms|earlylookup ms|baseline/candidate|
|---|---:|---:|---:|
|uniform|2.704520|3.097439|0.873x|
|hot|7.111680|8.230760|0.864x|

No substantialgain; rejectthisimplementation/no furtherkernelvariant. Lookupmovement requirespackedmetadata instructions; the measured regression doesnotprovepurelookup latencyirrelevant. ResourcegateprecededGPUrun. Session20368 builtspillfree, firstGPU97682failed255 fromHOSTharnesscopybug: uint16_tvector allocated2*n butcandidateDtoHcopy retained4*n. Fixedonecopy2*n, keptfailedlog. Rebuild80053 GPUfatbinSHA256 identicalbefore/afterhostfix741fde0a899158974e5b0a676a265b03a773114900957855e8cc3310aacb8e01. Baseline-onlyqualificationthenpairedgdb session92592 bothnormalexit0; baselineonlyvalues arecontrol/control, NOT candidateevidence. No reset/numericalfailure inferredfromhostoverrun.

## One diagnostic counterpass

Session65128 terminal0, samebinary andworkingSDK7.14/AQLprovider, kernelregex`mmb_routed_glu_kernel<128, 128`, iterationrange1, fourrequestedmetrics. Exactlyone firstuniformdispatch/kernel selected: original48dispatch7 andcandidate148dispatch8, eachgrid36864=144CTAs andsameLDS/no scratch. All8countervalues finite. Counters are aggregateSDKrawunits, notwalltimefractions orcalibratedstallpercentages; thissinglecoldfirstdispatch is diagnostic, notpairedperformanceevidence.

|raw counter|original|candidate|change|
|---|---:|---:|---:|
|SQ_INSTS_VALU|80160768|111643776|+39.27%|
|SQ_WAIT_INST_ANY|809482303|722424076|-10.75%|
|SQ_WAIT_CNT_ANY|446653832|564496508|+26.38%|
|SQ_WAVE_CYCLES|1841439371|1901667417|+3.27%|

Issue-waitcounterfellwhilecounter-waitandVALUgrew: thisdoesnotestablisha cleanlookupdependencywin. Profiledurations/timingsareperturbedandnotusedfortheABBAconclusion. Additionalpack/unpack/addresscode belongsinthecandidatecost; movinglookupsdoesnotmake itfree. No morecounter/tuningpasswasrun. Alljobs terminal, GPU/buildflockreleased.

Commands: prepare/build using`bench/run_iq2_lookup_gu_control.py --build .../build/server --output PRIVATE --run` (buildonly); resource/ISAreview; executeexistingbinaryundergdbwithprivatecopiedlibrariesandflock. CPUproof`python3 bench/check_iq2_lookup_payload.py`. Counterlauncherusesmatching`rocprofv3 --pmc SQ_INSTS_VALU SQ_WAVE_CYCLES SQ_WAIT_CNT_ANY SQ_WAIT_INST_ANY --kernel-include-regex 'mmb_routed_glu_kernel<128, 128' --kernel-iteration-range1`; actualCLIhasseparateargument`--kernel-iteration-range 1`. Exactcompile/linkandobject/libraryhashesadjacent.
