# Single-projection ring: remaining cost and closure

Session88411 terminal0, no build/variant. Samequalified90b23fcf binary, separateATTcaptures needed for different matchingordinals: productioncanonicalfused3rd=N128dispatch44; singleprojection11th=N128gate(primaryhiddencheck)dispatch45.64MiB,SE0/CU1/SIMD0. Allnumericalchecks pass. Canonical24completewaves×5120WMMA; single28producer+28consumercompletewaves,eachconsumer2560WMMA. Everywavefullystitched/endpgm; selectedcapturedmodule `.text` equalsqualifiedcanonical/candidateobjects. No truncation/drop/unknown/errorwarningsobserved. Completeobservedwaves are notallGPUwaves.

|Decodedentries perWMMA (allroles)|Canonical fused|Single projection|
|---|---:|---:|
|OtherVALU|12.591|13.734|
|SALU/control|3.904|12.630|
|Wait|1.748|3.562|
|LDSload|1.003|2.575|
|VMEMload|.565|.750|
|LDSstore|.194|.266|

DualVALU countsoneentry. WMMA denominators countissuednativeinstructions, notusefulFLOPsorissuecycles. Singleprojection'stwiceasfewops/call andproducerwaves are includedinitsnormalizedbudget; twoG/Ucalls arerequired forcompleteoperation. Lowerregisters/doubleproducerwavesdidnotreduceoverallinstructionpopulation. Lostfusedoperandreuse andindependentpolling/handoff addwork: minimumfragmentLDSloadratio itselfrisesfrom16loads/16WMMA to12loads/8WMMA, beforecounterpolls.

SingleconsumerGUreadyregion0x2dec..0x3090 totals1,990,013overlappingstallunits/(28×80packets)=888.40perconsumerpacket. Previouspairedconsumer-Bcapture was2070.7perpacket, butdifferentcaptures/work/scheduling mean thisisnotawallimprovementratio. CurrentBretired425,102;Barrived537,156;Bwritecompletion32,680;consumerLDS/WMMAregion3,962,933. Producerfourmaincodecvmcnt(2)waits3,903,977. Topconsumer0x3170 waitsLGKMfragmentdelivery(712,311units),then0x3264LGKM484,082. Ready latencyisreducedinscopebutcodec/operanddeliveryandprotocolremain, notanobservedglobalidlefraction. No hardwarematrixbusy/utilizationcounterwascollected.

Kerneltrace primaryN128packet incanonicalcapture: fused4.604ms versusG2.773+U3.007+post.200ms; othersinglecaptureG2.677+U3.077+post.200. Theseinstrumenteddurationsillustrateallrequiredstages, **not sustainedtiming claims**. AuthoritativewarmABBA remainscanonical4.98885/candidate5.64480ms (0.88380×). Postmaterialization~.2ms doesnotaloneexplainwholegap; twoG/Uworkandhandoffmustalso becharged.

Decision: fixeddesign correctlyaddressesprevioushighVGPR,4producerGUreadinessanddirectBduplication hypotheses, yetcompleteoperationloses. Noisolatedsubstantialremovablemechanism justifiesfurtherfence/bank/producercount/tilevariants. Close thissingleprojectionringfamily; no productionintegration. Anyfuturearchitecturemustdemonstrablyremovecompleteinstruction/trafficcost ratherthanciteperwavewaitreduction. Scope iscachedshared128rowX/256independentencodedtiles,notfullFFN/TPSorproductionroutecensus.

Offlineanalyzer/receipt retainsregions,topPCs,issuedcounts,rawsizeandcodehashes. Rawartifacts `~/.cache/ds41-runs/iq2-single-projection-att`. Bothcapturesuseunchangedcompiledbinary;separatecaptureorder/cachelimitsremainexplicit.
