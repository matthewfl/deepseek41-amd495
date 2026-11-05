# Actual dense-prefill indexer counter fixture

No forked scoring kernel: `bench/indexer_prefill_counter.hip.cpp` includes actual `ggml-cuda/ds4-indexer.cu` and explicitly instantiates `<DIRECT_B=true,CACHE_B=false,F16_Q=false>`. DefaultT2048,H32,D128,N65536,ratio2,start129024 matcheslate128Ksource-layer geometry. Optional `DS41_INDEXER_RATIO=1` givesN131072; no othergeometry knob. Inputs are deterministicavalanche-hasheddiversedyadic F32queries/F16keys, positiveheadweights, analyticalcausalvisibility. GPUfullfinite/mask validation and64independentCPUFP64spots run beforethreeevent-timed repeats. No sort/topk or model payload. This is diagnostic allocation, not servingadmission.

Densecoordinator DOES NOT inherit sparseprofile defaults: backend.cpp configure_gfx1151_sparse_prefill_kernel_defaults returnsunlessSparse; graph.cpp onlycastsindexqueries with LUCE_DS4_INDEXER_F16_Q=1. Runtimecacheflag defaultsfalse absentexplicit GGML_DS4_INDEXER_M32_CACHE_B. Actualprofile `<true,false,false>` confirms currentDensepath; do not enable sparseflags for thismeasurement.

Privategeneratedcompile plan: `~/.cache/ds41-runs/indexer-prefill-counter/compile-plan.json`, usingexistingreferencebuild'sscorerflags andlibraries. Source/scorerhashes retained. Build mustholdsharedexclusiveflock; noGPUexecutionuntilrootrelease. Counterplan selectsfirstexactscorerdispatch and excludescheckkernel; verifytracegrid512×64,workgroup256,N65536, zero scratch andnormalexit/alloracles. VerifiedGCEAsizeunit is32B; retainrawvaluesand distinguishrequestsfromphysicalDDR. GDB correctness launch: `flock -n ~/.cache/ds41-gpu.lock timeout 90s env DS41_INDEXER_RATIO=2 gdb --batch --return-child-result -ex 'set pagination off' -ex 'set auto-solib-add off' -ex run --args ~/.cache/ds41-runs/indexer-prefill-counter/control`.

## Root-executed actual counter receipt

Normalexit0, dispatch1 exact `<true,false,false>`,grid512×64/workgroup256,0scratch. Allfinite/causalmaskchecks and64FP64spots pass withmaxabs0. Root used `flock -w60` (NOT sourceplan'snonblocking`-n`); this execution distinction is retainedinreceipt.

RawGCEAread1,140,358,769 andwrite16,777,227, verified×32B:36.491481GBread+0.536871GBwrite,108.992743msprofiled =>339.732GB/srequests. Warmthree-repeat eventaverage107.832062ms. **Above245.314GB/sstreaming does not mean physicalDDR saturation or a fasterDDRroof**: counterdomain/cache/service/unitcalibration remains unresolved. The writecountcloselymatches536,870,912Bscoreowner; readrequests are below52.076GBsemantic388B/rectanglepairproxy. Uniquecompressedkeyset is only16,777,216B, but currentDIRECT_B/CACHE_Bfalse reloadsBfragmentsinside32headloops. IndexerF32queriesadd17.180GBsemanticreads; keyreads34.360GB;scorewrite0.537GB. Fragmentreplication/cache andadditionalweights/masksqualifythese sourcecounts.

Thiscasecorresponds late128Kratio2 indexsource layer:2048queries,start129024,65536backingrows,visiblefrontier64512..65536. Fullprofile includesratio1backing131072,earlierhistory,shorttails andcausalcone widths; do notextrapolateonecaseasall40layers. It measures scoreronly, notqueryprojection/topk/sort/fullmodel.

## Controlled CACHE_B=true test

Compile91247/GPU30557 exited0 underexclusive nonblockingflock; noqueuedjobs. SAMEactualscorerTU,onlyCACHE_Btemplate changes,false retaineddefault. BothnormalGDBruns pass64CPUFP64spots(maxabs0),fullfinite/causalmask,and**134,217,728F32scoreword bitwisecompare** withotherarm. GPUcomparisonowner536,870,912B existsoutsideeventtiming (notproductionadmission). Threeeventrepeatsbaseline101.435402ms,cached81.895935ms,1.2386×/19.3%cut. SeparateGDBinvocations, notsustainedABBA orservingqualification.

Resourcesactual85→139VGPR,both25,216LDS/0private/0spill; noassumedsameoccupancy. `cache-control-result.json` recordshashesandtiminglimits. `cache-counter-plan.json` selectsfirstexact `<true,true,false>` scorer inexistingbinary withfullcomparisonoraclesenabled. Rootownsnextcounterexecution. Nootherparameter/layout/math/precisionchange.

Root-authorized candidatecounter normal0: `<true,true,false>` dispatch1, GCEAread34,872,440×32=1.115918080GB,write16,777,227×32=0.536871264GB,86.874872msprofiled. Readrequestreduction32.7× versusuncached36.491GB, butstageonly~20%faster. This establishesregisterreuse removesrepeateddownstreamrequests, notthatDDRwasbottleneck; profilerrequestsnotphysicalDDR. Sameprecision/math.

Additionalratio1GDB39200 normal0: N131072,grid1024×64,all268,435,456F32scorewordsbitexactbetweenvariants,FP64spotsmaxabs0/allfinite/causalmaskpass,threeeventrepeats157.030930mscached. No separateuncachedratio1timingclaimed. Alllocksreleased; nofurtherGPUworkneededforthiscontrol.

## Separate prefill-local default patch

Qualifiedsourcepolicy: onexactgfx1151, F32query/T2048/H32 andaligned128compressedbacking6144..131072, absentexistingoverride defaultsCACHE_Btrue. Explicit `GGML_DS4_INDEXER_M32_CACHE_B`0/1/empty preservesexistingmeaning. DecodeM32(nt2..8) block retainsoldglobalbool; F16query/defaultotherdevices/shapesuntouched. Outsideguardusesoldkernel, preservingconfigured401408capacity andlargerhistories. No newflag/Weightsfield/scratchsize/allocatorcredit.

SmallCPUtest `bench/check_indexer_prefill_cache_policy.cpp` exercisesguardboundaries andoverrides(actualhelper,nottextmatch). PASS. PrivateproductionactualscorerTUcompile28199 exits0 underflock-w60/timeout120, noGPU. Initialcompileplanomitted`-xhip`andfailedbeforecompilation; correctedplanexplicitHIP. Rootbuild/serverintegrationstillrequired; thisreceiptisnottestedservingperformance. Fullrun49.56sindexerbudget×~19%scorerimprovement suggestsroughly9sbestsimplefamilysaving, NOTapproach1000TPSalone.
