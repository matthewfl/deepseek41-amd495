# Exhaustive installed BF16-output hipBLASLt: uncompiled source checkpoint

Existing prefill_bf16_lt only requested16heuristics; ALL16 returned onpriorBF16
outputrooflines. Thus24.4TF/srocBLAS/19.6TF/soutB andLt~15–19TF/s are tested
algorithms, NOT exhaustive all-installedsolutions. Old ffn-vendor probe DID
getAllAlgos+testall9 BF16input/F32OUTPUT solutions, groupedGEMM0; thatdifferent
outputtype does notcloseBF16OUTPUT coverage. No new GPUqueries or build here.

New standalonefixture reusesoldconversion/input/oracle/timing machinery:
getAllAlgos GEMM(T,N,BF16,BF16,BF16,BF16,F32), thenmatmulIsAlgoSupported forEXACT
shape/lda/ldb/ldc/batch/stride and256MiBworkspacecap. Logs ALLreturned/unsupported/
overbudget/eligible andold16membership, globalalgorithmindex+kernel/solutionname.
Callerchoosesoneshape; no automatic18-case run. CPU --list reports inventory:

| Role | M | K | Batch | Relevant N |
|---|---:|---:|---:|---|
|attention q_a|1280|5120|1|1024/2048 (4096/8192syntheticwider)|
|attention q_b|32768|1280|1|1024/2048 (4096/8192syntheticwider)|
|output B|5120|8192|1|1024/2048 (4096/8192syntheticwider)|
|shared gate orup|2304|5120|1|4096/8192 (1024memberreference)|
|shared down|5120|2304|1|4096/8192 (1024memberreference)|
|groupedoutput A|1024|4096|8|1024/2048 (4096/8192syntheticwider)|

Dimensions verified/tmp/ds41-roofline-tensors.json actualmodelmetadata; outputA
GGUF[4096,8192] becomes8groups[4096,1024] inmaintainedgraph. SameTNleadingdims
K/K/M, matchingstridedbatch offsetsMK/NK/MN forBOTHlibraries. Unlikeoldprobe,
outputA usesone stridedbatchcall perGEMM onbothsides, notserial8loops comparison.
NCtoken-major input packing and MXFP8weight/BF16input/output conversions remain
existingexplicitfunctions, outsideGEMM timing. No expandedweightcache integration.

Shortscreen3eventmedians/alleligible,30swallcap percase(default, max120s).
If cap expires coveragecomplete=0 withtimed/eligible counts, NEVERclaimexhaustive
timing. Top3re-ranked with≥600ms/3windows EACH; selectedwinner vsrocBLAS measured
alternating≥600ms/3windows/library. Fullfinite/fullNMSE/maxerror +64FP64dots/batch
onEXACTconvertedBF16operands; NMSEgates1e-5 (BF16outputrounding included). No
bitwise/F32input/modelquality claim. Gateappliesselectedwinner; othercandidates
onlyAPI/runtime screening, notcomplete numericalvalidation. No kerneldefaultuse.

Exposedknobs ininstalledhipblaslt-ext.hpp: GemmTuning::setSplitK/setWgm, via
GemmInstance::isAlgoSupported(algo,tuning,bytes),initialize(algo,tuning,...) andrun.
These areREAL APIs butNOTswept ininitialall-algorithmfixture; defaultcompiled
solutionknobs retained and kernelnamesrecorded. wavesCount isREADONLY heuristic
metadata, NOTa setter or measuredoccupancy. Never mutateopaquealgodata. Indices
validonlysame libraryversion;versionprinted, binaryhashreceipt required.

Runner preparesplanONLYwithout--run, nonblockingGPUflock coverscompile/copy/link/
gdbexecution with--run. No builds/GPUuntilparentreleased2048modelwindow. No
stackinstall, productionselector/loader/policychange. This is finiteinstalled
solution exploration, notproofcustomGEMMceiling or automaticwholeprefillgain.

Supported-count-first mode `--query-only --run` queries BEFOREpayloadallocation/
conversion kernels; it createsHIP/libraryhandles/descriptors only underflock,
printsall/eligible/legacy16 counts and exits withoutGEMM. ThisisnotCPU-onlyAPI
(theGPUagent/contextisqueried), so still requiresreleasedGPUwindow.
