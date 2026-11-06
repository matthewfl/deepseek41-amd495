# Current routed FFN four-stage counter sample

Session50365 terminal0, one combined GCEA pass, no build/model. Existing immutable pipeline-8192 loads allfourGGML DSOs from frozen full464TPS runtime at four128k-fused64-marker-profile-v1/runtime (bc393863). Publicincludes/ggml.c/mmb.cuh diff294b710d..bc393863 empty; existing bulk tensor/operator ABI compatible. Offline ldd+SHA receipt retained. Allthree routing scenarios fulloutput/replay bitexact,NMSE0; counterselection specifically scenario0uniformpacked8192, not allthree averaged.

ShapeD5120,H2304,E384,R6,T8192;128routes/expert,48authenticnativeFP4experts+336compactIQ2GU/Q2down. Nativepayload902,430,720B from official six-address spans. Existing fixture does not accept the85actualroutehistograms; no such mixture/reuse claim. This is model-freehipMalloc-backed fixture, not productionmapped-ownertraffic.

|Stage|Same-pass ms|Read GB|Write GB|Read GB/s|Write GB/s|Useful dot TF|Useful TF/s|
|---|---:|---:|---:|---:|---:|---:|---:|
|compactGU|114.8902|10.35850|.235764|90.160|2.052|2.029372|17.664|
|nativeGU|20.92776|3.872752|.029754|185.053|1.422|.289910|13.853|
|compactdown|64.25396|7.519907|.879676|117.034|13.691|1.014686|15.792|
|nativedown|9.78320|.465991|.124875|47.632|12.764|.144955|14.817|

Only dispatches80/82/85/87 selected, each fifthmatching exactkernel, fullycontained scenario0packed8192marker. GridCTA X18/36/40/80,Y769descriptorcapacity; otherformat/sentinel descriptorsreturn, so Y769 is not769activeexperts. Usefulwork counts actual336/48uniformexperts; excludescodec,quantization,activation,combine/shared. Counters andduration come from identicaldispatches; no warm-timing denominator substitution.

GCEA read/write SIZE_REQ sum×32 uses sameSDK7.14/provider and empirical32B store/stream calibrationdomain. SDKdescriptions empty; these requestedbytes are **not independentlyprovenphysicalDDRtraffic**. Readonly245.314GB/s comparator is not an additive read+writeutilization roof. Do not scale this uniformfixture bandwidth across actualserver or inferDDR saturation/globalidle.

Offline ISA extracted from exact hashpinnedfrozenDSO, mmbbundle43; allfourselectedkernels containnativeBF16WMMA (staticcountscompactGU16,nativeGU32,compactdown32,nativedown16) andzeroactualscratch. Codeobject/ISA hashes retained in isa-receipt.json; fullISA stays inartifact. Counterpass itself did not captureloadedmaps/codeobjects, so this is offlineDSOresolution+hash+selectedsymbol/grid/resourceprovenance, not captureddevice-textidentity.

Historicald39802f56302 nativeGUread3.3455GB versuscurrent3.87275GB: **no nativeGUrequestreduction demonstrated** (~15.8%increase). NativeGUduration29.9727→20.9278ms is lower, but separatepasses/libraries/cacheeffects preclude treatingdifferenceas isolatedpacketloadercausality. Nativedownread.4871→.4660GB (~4.3%lower),duration14.1555→9.7832ms. Compactread/timing remains similar. Nativepacketloader's knowninstructionreduction does not imply lowerGCEAreadrequests. This receipt supersedes staleproxy for currentfixture table only.
