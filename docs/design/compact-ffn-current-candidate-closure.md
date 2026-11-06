# Canonical compact FFN: current candidate closure

Source/retainedATT synthesis only; no build/GPU. No supported substantial nextGUcandidate is identified. The remaining rawmatrix gap alone is insufficient to authorize another packet/prefetch/bank variant.

Canonical mmb.cu mmb_tile_gemm_glu initializesload_regs(0)→store_lds→barrier, then eachK64iteration callsload_regs(next) **before** currentWMMA. DS41_MMB_IQ2_PREFETCH storescompresseduint2gate/up packets plusoriginalhalfscales. Aftermatrix,barrier→nextstore_lds(codecgrid/sign/scale/BF16round)→barrier. Thus ordinaryall-wave globalrawprefetchalreadyexists; itisnot anuntestedproducer/consumerqueue. SHORT_A retainsonecurrentG/Ufragmentgroup plusfourBfragments,not gratuitousfullAunrolling.

|Measured mechanism/control|Qualified result / why not a new candidate|
|---|---|
|Halfscale packing drains nextglobalpacket beforecurrentWMMA|Raw32SROArepairmovedbothactualATTdrainsafterWMMA;completeATTprovedremoval. Uniform1.0177×,hot.9925×includingone8Bspill;nointegration. Seeiq2-raw32scale-sroa-measured/att.|
|Ordinarysame-waveK32doublebuffer|SeparatefromcanonicalK64rawprefetch;actual344Bprivate/181spillfailure. No demonstratedoccupancy/throughputbenefit.|
|j-outerBfragmentprefetch|ActualISAoverlap,same253VGPR/private0;slightregression. iq2-gu-ablation.|
|FulltileTAIL=false|RealEXECguardremoval,fullbitexact,sameresources;1.02156×. Not raw38TFgap explanation.|
|NT384/NT640specializedproducerbarriers,independent3GUring,consumerB2+2ring,singleprojection8+8ring|Distinctalgorithms,fullyqualifiednegativecompleteoperations. Do notconflatewithordinaryregisterprefetchorreopenwithoutnewdata.|
|Codecglobaltablelookup/floatBF16round/requestlayout|SignedLUT,nibbleF32scale,BF16tables,AoSoAallqualified;removingdependencies/requestoverfetch didnotproducecompleteFFNgain.|
|BF16weightdecoderreplacement/vendorGU|CustomexpandedBF16negative;actualmatchedcompactvendorF32edgeincludingexpansionalso negative. No claim everylibraryforeveryfutureformatclosed.|

Uniformcanonical~17TF useful versussteadyvaryingraw~38TF is a work/schedulinggap, not proof of one removablelatency. Raw hasdifferentWMMA/waveamortization,control,operandhistory/entropy andoutputwork. HeldK16GU still~29.78TF withitscontrol/barriers;actualcompleteATT showsWMMAissueandscalar/control populations, not measuredwholedeviceidle. Quantizedcodec adds~12.6otherVALU/WMMA. Existingexactcontrols reduceindividualwaits withoutreducingcompleteinstruction/operand/synchronizationcost enough. No newregister/livenessbudget removes a knownlargepopulation forfree.

Down: Q2scratchSROAfixalreadyintegrated;currentuniformcounterpasswritecompact.879676GB+native.124875GB=1.004551GB versuslogicalF32routedoutput49152×5120×4=1.006633GB. Thisnearcompulsoryoutputwritevolumeisnotproof reads/codecoptimal,butprecludeslargewrite-byteeliminationwithoutchangingintermediatearchitecture. Sortedintermediates/store-onlytests andscale-packetprefetchalreadyclosed. Nativepacketloaderiscurrentintegratedgain,notnextuntestedproposal. RemainingreadamplificationcannotbecalledDDRboundwithoutcache/issueevidence.

Decision: stop this family. Broaderreuse/precision-preservingarchitecturemustcome fromanewcomplete-operationbudget ornewactualprofilebottleneck; no randomparameter/codecvariant. Currentservingprecision/adaptivepolicy unchanged.
