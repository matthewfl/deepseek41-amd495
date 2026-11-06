# Later-call canonical full/bypass ATT pair

ONE approved no-build pair using SAME immutable v2weight-reuse binary30b1b5d3…, sources/DSOs/providerhashes pinned. GDBreturned0/normalexit(inferior564032), all original fulloutput/independentBF16/CPUdecode/varyingactivation/signal and7immutablechecks passed. No newdata, devicecode or productionchanges. BeforeGPU an expectedproviderSHA transcription typo stopped launcher; emptyfailedprelaunchdir preserved, mechanicalconstant corrected from priorqualifiedreceipt. No SDK/GPU had started then; onlyONE capture actually ran.

Unambiguous fixedsourceclosure: numericaldiagnosticcalls1full/2bypass. Sixteen timingsamples eachhave exactlyonewarm+fivemeasuredcalls. Sample14(window3,j2,lastfull) matching87–92; sample15(window3,j3,lastbypass)93–98. Select explicitlist92 98, nothyphenrange92-98. InstalledCLI joins`92, 98`; cachedSDKparser tokenizescommas/spaces andinsertsintegers individually, onlyhyphenexpandsinterval. Cachedsourceidentity toinstalledtool notclaimed; actualCSV independently confirms98matchingdiagnosticcalls,92→dispatch100full,98→106bypass, EXACTLYtwoATTfiles. Selection sixthcall/fifthmeasured ofeachsample. NoCPUoraclecopies betweenthese two samples.

Before92:2numerical+89timingcalls, roughly225–240ms cumulativeGPUcontext from2–3msretainedcalls; before98 about240–255ms. This discriminates firstnumericalcalls from laterrepeatedcalls, NOT seconds-long steadyDVFS, serving or productioncache behavior. Capture itself mayperturbcontext. All timingwindowvalues remain logged as diagnostic, not a newunprofiled wallcomparison.

64MiB,targetWGP1/SIMD0,SEmask1,same qualifiedSDK/providerrecipe. Full12observedwaves×5120WMMA=61440, allaccepted/zeroexclusions;24recordedoccupancyevents match. Bypass16×5120=81920, allaccepted;32events match. Max4recordedresidentwaves. Captured.text328144B SHA7c9cb9ac… and.note21544B SHA4c26ee29… byteequal frozen. Nooverflow/error reported. Missingfrequency0 andshared numinsts/stitched-writer caveat remain. Observedwave completeness is not globalcoverage. Differentfull12versuscold16wavepopulation precludes directenveloperatio-to-speedclaim.

Same successfulissue=`time+stall`, sameopcode andordinal predicates aspriorraw/coldanalysis. Exactly4resident/all4insideWMMAcore pooleddelta p50/p90/p99: warmfull17/51/177ticks; warmbypass17/35/121, versuscoldfull17/46/162 andcoldbypass17/35/117. Rawactual remains17/17/17. These are rawshader ticks, notcalibratedcycles/ns orglobalbusy.

| Perwave median/P90/P99 ticks | Coldfull | Warmfull | Coldbypass | Warmbypass |
|---|---:|---:|---:|---:|
| K64stage |6051.5/8267.7/16999.79|6019/8199.3/9231.54|1420/2025.6/2573.4|1470/2147.8/2949.22|
| K16-only |430/582/737.61|414/569.1/718.84|467/610/745.22|465/603/755.61|
| Within16 |45/153/323|42/137/323|51/170/340|51/170/340|

Thus fullstagefrontiermedian andP90persistlatecall; thefarP99coldspike shrinks. This supports a recurringstage pacingtax within thisdiagnosticcontext, not onlyfirstcalltranslation/cachetail. It does not identify onehardwarecause or establishthatalllongstalls aresteady serving. Warmfull containsone14932tick within16outlier retained inanalysis.

Warmfull pooledgaps>1000:229stableSAMEfourresidentlifetimes allfourNEXTWMMAmod64=0,sameKstage;60allstagefrontiers/differentK;2cohortturnover;oneintragroup andonepartlyfinishedcase. Warmbypass188stablefour/sameKstage plus3cohortturnover. This remains phasecoherence of nextmatrixwork on one observedSIMD, not wholeWGPbarrier arrival. No randomstagger/delay ornewarchitectureproposed.

Envelopeaccounting: fullN61440, envelope2896647=17*(N−1)1044463+excess2016923−deficit164739. BypassN81920, envelope2464286=1392623+1214652−142989. Arithmetic identity of sampledWMMAenvelope only, notphysicalWMMAutilization, savedwallbudgetorT P Sforecast.

Offline reproduce: `python3 bench/analyze_actual_raw_wmma_att.py ~/.cache/ds41-runs/iq2-weight-reuse-runtime-warm-att-v1`; this addswarmarms andwritesNEWwarmreport withoutoverwritingrawreceipt. bench/run_warm_weight_reuse_att.py records exactlaunch/pins/sourceordinalparserqualification. FullrawATT/waveJSON/codeobjects remain in cacheartifact; capture-hashes.json pins all. CurrentREADME corrects priorlocalbarrier wording: measured [local-fence ring](../iq2-gu-local-fence/README.md) is ring-specificnegative, not blanketqualification ofallcanonicalbarrierrewrites.
