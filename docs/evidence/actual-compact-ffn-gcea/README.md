# Actual-roster baseline compact FFN DRAM discriminator

Two bounded existingbinary processes, session49201 terminal0, GPUlock released. No compile/fullmodel/newcandidate. Exact actualcaptured layer8position2048 roster+BF16input, T8192/all384format16/epoch0; preparedGGUFbaselineweights, NOT authenticatedcapturedpayloadbytes. First four productionclasses only, dispatch15–18; actual_wide_gu excluded. Bothprocesses retain CPUspotdecode, all113246208hiddenBF16words and41943040finalF32word bitexactchecks. Other benchmarkrounds are sideeffects, NOT newperformanceclaims.

|Class|ReadGB|WriteGB|Profiledms|Read+writeGB/s|SARBstalled separatepass|
|---|---:|---:|---:|---:|---:|
|IQ2BIG GU128×128|10.872558|.248723|140.038112|79.416|.50034%|
|IQ2SMALL GU64×64|2.727572|.015832|25.409245|107.969|.01255%|
|Q2KBIG down128×128|12.534392|2.983299|88.293143|175.752|.04813%|
|Q2KSMALL down128×64|4.231420|.831908|17.200604|294.369|.72227%|

All fourbins/denominators finite/nonzero. Two GCEAevents/pass per auditedhardwarelimit. Sizecounts*32 perofficialsource; eachbyte/rate normalizedwith SAMEdispatch/pass timestamp, ratios use SAMEpassALWAYS_COUNT. Allrawcounters/commands/resources/checklogs retained. SARBpass durations differ; do not usecrosspassdenominators.

Readroofcalibration gave240.45GB/s for2GiBrequested,readsize+.0268%,SARBstalled59.82%. ActualDOWN carries muchmoreexternalread/write traffic thanGU; do not assume it is simplycompute-limited from lowerusefulTF/s. Conversely lowSARBstalled differsstrongly fromreadroof. SMALLdown294GB/s combinedrequests exceedsread-onlyreference, which is NOT a universalmixedread/write busceiling. This exposes a calibrationlimitation, not proof of impossiblehardwarebandwidth: readreference did not independentlycalibratewriteusefulbytes, requestamplification, cachewritebacks or allcountertiming boundaries. No percentagephysicalDRAMutilization is asserted.

Sourcehypothesis worthchecking beforeanylayoutrewrite: DOWN writesF32routeintermediates, GU writesBF16hidden; combined measuredDOWNwrites3.815GB versusfullroutedF32logical49152*5120*4=1.007GB. That suggests request/writebackamplification or measurementsemantics to resolve, NOT automatically3.8xusefulDDRwrites. `mmb_store_tile` stages16×16 theneachwavewrites16scatteredrows×64B in twofloat4stores/lane; neighboringMtiles fillothercachelinehalves over time. `ds41_bulk_combine` laterreadsF32routeintermediates infixedrouteorder. A futureexactcontrolcould testcoalescedfullcachelineepilogue placement/counterwritecalibration beforefusingmath; removingroutebuffer/atomiccombine would change reductionorder and is notauthorized. Currentdata do not establish that epiloguewrites explain88ms; payloadread/issue/LDS stillrequireevidence.

Existingactualrostercomputed40,192hotroute rows for48hotexperts; descriptorhistandweights unchanged. This is the relevant skewedbaselinecontrol, notuniform128routes/expert. It stillrepresentsoneactualcapturedlayer/band, notwholemodel or128KservingTPS. No nextGPUjob queued.
