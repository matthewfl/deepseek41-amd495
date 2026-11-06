# GCEA request domain: cache-reuse calibration

One unchangedkernel/geometry, fivefootprints+emptycontrol, session57267 terminal0. No model,powerpolicy/cacheflush/cachehintchanges. Compile~1s and initialGDBfullchecksum pass. Allsixprofileprocesses return0 andCPUmod64checksums exact. Everyselecteddispatch is7thmatching cache_request_read aftersixwarmcalls;640CTAs×256threads,2048B LDS,scratch0. SameinputhipMallocdevicepointertype2. Nonemptycases eachissue8GiBlogicalreads (runtimeouterrepeat),allwordscontributetochecksum. Binary/source/deviceobject/ISAhashes andofflineidentical-envldd retained.

|Total allocation|Within-dispatch repeats|Logical read GB|GCEA read GB|GCEA write bytes|Same-pass ms|Request read GB/s|
|---|---:|---:|---:|---:|---:|---:|
|1MiB|8192|8.589935|.001053472|960|4.534970|.2323|
|4MiB|2048|8.589935|.004263936|51840|3.651368|1.1678|
|16MiB|512|8.589935|8.521820736|389792|10.852329|785.253|
|64MiB|128|8.589935|8.588759456|477696|10.649484|806.495|
|2GiB|4|8.589935|8.592138688|1653248|35.253649|243.723|
|Empty|1|0|.000004032|288|.006040|.6675|

GCEA_SIZE_REQ_sum×32 usesexistingempirical32Bcalibrationdomain. Read/logical ratios.00012264,.00049639,.9920705,.9998632,1.0002566. Smallcasesfiltermostrepeatedreadrequests;16/64MiBcasescountnearlyalllogicalreadsat~785–806GB/s,whilelarge2GiBcasecountsmatcheslogicalandservices~243.7GB/s. Thususing245GB/slargefootprintstreamasasupremumforallGCEArequestsisnotdefensible;theindexer339GB/srequestsampleisnotinherentlyinconsistentwiththiscalibration. Evidenceisconsistentwithcache-deliveredtrafficcountedatthisrequestdomain;itdoes **not** independentlyidentifyphysicalDDR/UMCbytesoroneexactcachelevel.

**Allocation size is not simultaneouscacheworking-set size.**640CTAs runinresidentwaves;onlyresidentsubsetsrepeatedlyreadtheir disjointstridedshards. A64MiBtotalallocationcanthereforehavesmalleractiveworking-set servicedbycache. NoL2/L3capacityclaimfromthe4–16MiBtransition. Acrossdispatchplacementcanchange;withinrepeatstabilizesCTAownershipbutnotnumberofresidentCTAs. GPUreported2MiBL2/32MiBL3andCPUCCD32MiBL3areseparatecontext,notidentityorcapacityproof. No hardwarecompression/dedupmechanism isassumed.

Writecounterbytes do nottracktheconstant5120Bchecksumoutput: cachedstores,writebacks/ownership traffic,requestgranularityandotherattributedrequestsremainpossible. Emptycaseisreportednotautomaticallysubtracted;noise/coherencyarenotprovenadditive. Do notreplaceeventrequestbyteswithusefuloutputbytesorcalltheirsumphysicalDRAMutilization.

## Compiler / identity gates

Actualrepeatedglobal_load_b128 atPC0x2000 remainsinsideouterrepeatbackedge;noinvariantloadelision. Itusesnormalglobal-loadencodingwithnoGLC/DLCcache-bypassflag,matchingoriginal2GiBstream_loadencodingcachebits.13logicalVGPR/2048LDS/private0. Emptycompilerbarrieremitsnohardwarefence/cacheoperation. Hostchecksumchecksall640outputsagainstindependentclosed-formsum,includingruntime repeats. Countertrace recordsidenticalselectedkernelname,resource/gridandordinal8dispatchID(init+7reads)foreachcase. Frozenbinary/objecthashpinscompiledkernel;passdidnotcapturedeviceobjecttrace/processmaps,soclaimofflinebinary/ISA+selecteddispatchprovenance,notruntimecapturedtextidentity.

Sourceandreproductionfrom5deee0b4,plan/commandsandallrawCSV/logshere. Optionalacrossdispatch1/16MiBrepeat1controlswere **not run**. Noadditionaltestsneededforthecurrentdomainnarrowingconclusion;higherresolutioncache/UMCidentificationwouldrequireindependentarchitecture/counterevidence. No productioncodechange.
