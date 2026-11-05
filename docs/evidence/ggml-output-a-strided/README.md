# Actual GGML grouped output-A: clean strided BF16 conversion

Fixture `bench/check_ggml_output_a.cpp`; backendcandidate source56eebecc (parentintegrated16dace9e). No customkernel/math/precisionchange infixture. RealGGML MXFP8 weight[4096,1024,8], F32storage[4096,8,2048] permuted0,2,1,3 into[4096,2048,8], strides4/131072/16384. OneMUL_MAT outputs[1024,2048,8]. All eightweights differ and inputvalues varyacrossgroups/tokens/components. No artificial contiguousshortcut.

Canonical CPUreference independentlydecodes originalMXFP8 payloads and roundsF32activationstoBF16; eightordinaryTN BF16GemmEx/F32acc/BF16outputcalls provide the full16,777,216-element oracle.64 additionalFP64spots decodeoriginalblockcodes/scales directly anduseBF16roundedactivations; compareBF16rounded FP64sum. EveryABBAprocesspasses bitexactfulloutput andzero64spoterror. This is operatorprecisionqualification, notmodel-levelquality.

## Paired warm graph timing

Samebinary, immutablecurrent-mainbaseline libraries versusidenticalcopieswith ONLYcandidate libggml-hip replaced. SHA256s inpaired-libraries.json; otherthreeGGML libraries identical. InstalledhipBLAS/rocBLAS unchanged. Processorderbaseline/candidate/candidate/baseline, independently for eachbacking. Everyprocess runsfullquality,2warmgraphs, then4windows×3graphs; HIPevents andCPUsynchronizedwall recorded. Medians belowaggregate8windows/arm, notsinglecoldlaunch.

|Actual graph backing; scratch pool|CPUbaseline ms|CPUcandidate ms|ratio|
|---|---:|---:|---:|
|native hipMalloc; nativepool|15.109688|10.985230|1.37545×|
|lockedmappedGraphBuffer; nativepool|16.747339|11.236033|1.49050×|

CPUwall closelytracksHIPevents (bothincludedinJSON). Useful dot137.438953GF/graph; allconversion/packing/GEMM/outputpromotion included. Noisolatedmatmulonlyspeedup presented. Firstolderfullprofile-frozenbaselineGDB also passed~15ms, but pairednumbersusecurrent-main copiedbaseline, notcross-versioncomparison. Source/libfrozenbeforeproductionrebuild; alljobsunderexclusiveflock, unchangedpower/clocksettings.

## Legitimate mapped owner and important scope limit

`DS41_OUTPUT_A_GRAPH_MAPPED=1` usesexisting `ggml_backend_cuda_set_host_spill` before normal GGMLctxallocation: queryactualnativefree, reservefree+512MiB runway, bounded1GiBhostallowance. The backend therefore creates itsnormalCUDA-buffer owner via hipHostMallocNonCoherent, hipHostGetDevicePointer same-addressverification andmlock. No unregisteredpointer, manualtensor-datarebind or fabricatedworkspace receipt. Graphowner370,147,328B, hipPointerGetAttributes memoryType1forweight/input/output. Disableplacementpolicyimmediatelyafterallocation; ordinaryownerdestruction frees/unlocks andfixtureassertslivehostspillbytes0. Independentreferencebuffers remainnativehipMalloc/type2.

This matchesmappedGRAPHstorage, **notproduction'smappedPoolPhysicalArena**. Poolallocationisnative-first andonlyfallsbackafterrealOOM; noVRAMfiller orfakeOOM wasused. Actualproductionlogs provebothGraphBuffer andPoolPhysicalArena mappings, so thisfixturedoesNOTreproduceeveryproductionbacking/cache/APIcondition. Theoriginal15msnativebaseline and16.7msmappedgraphbaseline doNOTexplainorboundthefullprofile195suncoveredintervals. Do notscale1.49×tonewserverTPS.

## SDK API and memory-copy trace

BaselineSDK21633 terminal0: firstactualgraph emits8hipMemcpy2DAsync, includingCPUAPI1.452060ms sum onthiscoldprofile; expectedwidth16384/height2048/srcpitch131072/dstpitch16384 fromactualshape/source. CandidateSDK82961 terminal0: **ZERO hipMemcpy2DAsync**, eightNC `convert_unary<float,BF16>` kernels, eightweightdecode/GEMM/outputpromotioncalls. BothtracesincludeindependentreferenceeightGEMMsafteractualgraph. Fulloraclepassesinboth. MemorycopytraceexplicitlyenabledalongsideHIPandkerneltrace: wholeprocess30eventsbaseline/7candidate includeuploads/oracle/downloads andmustNOTbeinterpretedasOAbytes. Candidateprofileusedmappedgraphmode, baselinefirsttracewasnativegraph, so noAPIprofiletimingA/Bclaim fromthesetwotraces. ZeroAPIcount is astructuralexecutioncheck, not aGPUidleassertion. RawtraceCSVhashes andfilteredAPI/copy/kernelrows areinJSON.

## Reproduction

Buildwithhipcc-O2, GGMLinclude+srcpaths, frozenGGMLlibraryrpath, hipBLAS; seebuildrecipein../current128k-dense-role-audit/qb-control-build.md withsource `bench/check_ggml_output_a.cpp`. Always setLD_LIBRARY_PATH explicitlytothepairedsnapshot, notmutablemain. Run `check-ggml-output-a --run`; optionalDS41_OUTPUT_A_GRAPH_MAPPED=1; DS41_OUTPUT_A_TRACE_ONLY=1 skipswarmtimings afterquality; DS41_OUTPUT_A_TOKENS supports512/1024/2048, only2048qualifiedhere. Archivedrun-paired.py useslocalimmutablepathsandGDB; it is not aproductionlauncher. Compile10509 andmapped-optionhostrecompileterminal0; baselineGDB22165/mapped24906, paired54681 andSDK21633/82961allterminal0. No further tests queued.
