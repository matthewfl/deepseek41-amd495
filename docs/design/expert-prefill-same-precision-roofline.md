# Expert prefill roofline at the actual BF16 WMMA boundary

Source-only arithmetic, no new build/benchmark. ModelD5120/H2304/E384/top6 confirmed by prepared metadata and maintained actualoperator fixtures. Q below is routed querycolumns FOR ONE EXPERT, not total promptrows. Four2048streams produce8192tokens*6=49152routes; perfectly balanced384experts meansQ128. Different learned histograms require their actualcounts.

Precision is held fixed in the compute comparison: decodedweights and dotoperands occupy BF16storage, WMMA accumulatesF32. NativeFP4 policy additionally quantizes activations/hidden toFP8values then stores thosevalues asBF16; compact usesBF16rounded activations. Thus storage/computewidth match, but existingnative andcompact numericalvalues are NOT identical. No claim comparesBF16dots toINT8/TOPS or assumes a modelprecisionchange.

## Exact byte and dot formulas

IQ2_XXS block256 has66bytes; Q2_K block256 has84bytes. Perexpert compact gate ORup:2304*(5120/256)*66=3,041,280B; fusedGU6,082,560B. Compactdown:5120*(2304/256)*84=3,870,720B. Total9,953,280B. Native separate officialFP4code+scale payload isMK/2+MK/32; GU12,533,760B, down6,266,880B, total18,800,640B. This is actualscaleper32 layout (`mmb-ds41-bulk.cuh`, scaleoffsetK/32), not an assumed4bit-only size.

GU useful dotFLOPs=4DHQ (twoGEMMs), down=2DHQ, total6DHQ. Ideal perexpert GU moves2DQ BF16input once and writes2HQ fusedhidden; down reads2HQ and writes4DQ routedF32output. Therefore pipelinebytes=Wtotal+(6D+4H)Q, countinghiddenwrite+read. No gate/up F32 intermediates are materialized: fusedGU avoids separate gate/upwrite+activationread (16HQ bytes for twoF32projectionoutputs), but retains2HQhiddenwrite and2HQhiddenread. These are optimistic fullmatrixonepass bytes, excludingconversion, grouping, routing, combine, cachemissamplification andnativehiddenquantizationpass.

|Q|GU FLOPs|down FLOPs|BF16 GUinput B|BF16 hidden B|F32 downoutput B|
|---:|---:|---:|---:|---:|---:|
|1|47,185,920|23,592,960|10,240|4,608|20,480|
|32|1,509,949,440|754,974,720|327,680|147,456|655,360|
|64|3,019,898,880|1,509,949,440|655,360|294,912|1,310,720|
|128|6,039,797,760|3,019,898,880|1,310,720|589,824|2,621,440|
|256|12,079,595,520|6,039,797,760|2,621,440|1,179,648|5,242,880|

Arithmeticintensity includes correspondingweight+input+outputbytes:

|Q|compactGU F/B|compactdown F/B|nativeGU F/B|nativedown F/B|compactpipeline F/B|nativepipeline F/B|
|---:|---:|---:|---:|---:|---:|---:|
|1|7.74|6.06|3.76|3.75|7.08|3.76|
|32|230.26|161.54|116.07|106.79|201.66|112.80|
|64|429.40|275.72|223.96|191.80|362.12|212.11|
|128|756.57|426.42|418.43|318.62|601.37|378.87|
|256|1222.18|586.77|739.50|475.97|898.03|624.28|

A hypotheticalsameprecision50TF/s compute roof crosses200GB/s at250FLOP/B, or273GB/s at183.15FLOP/B. These are requested scenario ceilings, NOT measured hardware sustainedperformance. Idealpipeline crossoverQ is compact40.93/native77.31 at200GB/s, compact28.72/native54.26 at273GB/s. AtQ128 bothGU/down/allpipeline exceed bothbalancepoints. AtQ1 they are stronglyweightbandwidthbound. This is why balancedMoEprefill is routedGEMM, not independentGEMV; beinganMoE does not eliminate reuse across the128routedqueries of each expert.

## Ideal DDR versus actual tile traffic

For uniform8192, useful expertFLOPs/layer=3,478,923,509,760 (3.479TF). Allcompactweightbytes3,822,059,520B; allnative7,219,445,760B. Summing independentexpert pipelineI/O gives compact5,784,993,792B, native9,182,380,032B (=7,219,445,760 weight +1,962,934,272 I/O). Minimum dotcompute time at50TF/s is69.578ms/layer; compactidealbyte time28.925ms at200GB/s or21.190ms at273GB/s. Those are optimistic componentbounds, not servingTPS.

Sharedinputunique storage8192*5120*2=83,886,080B is smaller than summingperexpertGUinput503,316,480B because eachtoken routes tosixexperts. Cache reuse can reduceDDR reads; eachdifferentoutputchannelCTA can reread thoseinputs, increasingrequesttraffic. Hiddenwrite226,492,416B plusreadsame, routedF32write1,006,632,960B; downstreamcombine readsrouted andshared thenwritesfinaloutput, additionalcost notincludedabove. Nativehiddenquantization reads/writesanother2HQ each fornative routes and inputconversion can writebothcompact/nativearrays. Use actualmixedfraction, not allnative blankettraffic.

CurrentBIG BN128 restreams/decodes weights for each128querytile. Foroneexpert weight traffic is approximatelyW*ceil(Q/128), ignoringcachehits; so atQ256 it readsweights twice rather than the idealonepass. With thisrepeat the pipelineAI atQ256 returns601.37compact/378.87native, equalQ128 underthe simpleI/Omodel. LargerQdoesnot automaticallydoubleintensity with fixedBN128. SmallclassBN64 and nonuniformtails require their owncount; inactive16column WMMAfragments are skipped, so descriptorcapacity is notissueddotpadding. No measuredDDRtraffic is inferredfromthese sourcecounts.

## Tiled GEMM resource limit

CompactBIGGU is BM128 outputchannels ×BN128 routedqueries, Kstep64, WTM32/WTN64,8waves/256threads. Decodedgate/upLDS plus activationLDS are(2*128+128)*72*2=55,296B including8elementrowpadding. Fullweightmatrix neednotfitLDS: onlycurrentK64tiles reside there, reusedacrosscolumns. Current kernel253logicalVGPR (resourceallocationgranularity separatelyapplies), no spills, and55KiBLDS supportsabouttwoCTAs/WGP/fourwaves/SIMD underpreviousqualifiedgfx1151resourceproof. Registeraccumulators, code/address work, exactcodec, barriers andmemoryhierarchy suppress achievable issueperformance despite highidealAI. PriorBM32occupancycontrol doubledtheoreticaloccupancybutdidnotimproveperformance; BF16expansionandSOAcontrols likewisefailedmajorwin. Hence highAI shows opportunity for betterGEMMexecution inprinciple, notproof anuntestedkernelwillreach50TF/s.

Sources: `ggml/src/ggml-ds41-bulk.h` actualscratchplanes; `ggml-cuda/mmb-ds41-bulk.cuh` BF16input/nativeFP8valuequantization/fusedGU/down/combine; `mmb.cu` templategeometry/TAILguards; `ggml-common.h` IQ2/Q2blockdefinitions; preparedmodelmetadata and `docs/evidence/prefill-gu-counters/README.md` calibratedscope/resource corrections. This model excludes sharedFFN,denseattention/Engram and allother modelwork; no1600TPSresult is derived.
