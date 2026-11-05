# Attention/indexer stage budgets and next measurement

Source-only, noGPU/build. Profile-supplied family durations are148.3036sattention and49.56sindexer over1350.421s/524288prompttokens. These family-duration sums are NOT exclusive wholewalltime; do notadd them as criticalpath. Useful causal dot counts and rectangleindexer counts come from the audited2048bandplan; exact executedpadding/shortfallbacks differ. Logicalpayload estimates are from the representativeoperandmodel, not measuredDDR.

|Stage|UsefulPFLOP|UsefulTF/s overfamilyduration|LogicalGB/s overfamilyduration|Illustrative1000TPSstagebudget|RequiredusefulTF/s atthatbudget|
|---|---:|---:|---:|---:|---:|
|Attention|0.816938|5.509|232.58|57.577s|14.189|
|Indexer|0.463514|9.353|449.47|19.241s|24.090|

Indexerrectangleproxy0.470313PF gives9.490TF/s now,24.443TF/s atproportionalbudget. Budgets scaleexistingfamilydurations by388.240/1000; these are an explicit illustrativeallocation, not a proof that eachstage MUST meetthatfixedfraction. Attentionpayloadatthatbudget599.05GB/s; index1157.70GB/s. Comparingthese logicalrequests to245.314GB/s measuredstreamingDDR as ifphysicalwouldbeinvalid: cachehitpaths canreduceDDRrequests, conversion/selection/copiesaddwork, andsampling/modelscopesdiffer.

Lateband pressure is structural: attention selectedwindow caps512+128 but ratio2/ratio1compressedbacking grows to65536/131072, affectingcachelocality. Indexerrectangles growwithhistory despite32querykeyreuse; onlysource layers score. Nearend causalcone removesmanyupperlayerrows, so no inference of40equallayers orconstantbandcost. Actualperbandduration comesfromfullprofilebandanalysis, notthesefullrunaverages.

## Bounded existing-binary counter control

`counter-plan.json` hashes existing `attention-dense-overlap/control`, source andheader. That directory's source now contains bothpreservedproduction `baseline_two_pass` andexperimentalprefetch QK; the plan deliberatelyselectsfirstBASELINEpack/QK andfirstsharedsoftmax/PV. No rebuild or changedoracles. ExistingFP64attention/densespots andfulloutput/scorebitchecksremain. Selectedkernelscanbelongtodifferentidentical-dataoracleiterations; verifyexact4selecteddispatches andshapes, neverassumeoldIDs. Datascope:2048queries,H64,D512,65536compressedbackingrows,ratio2causalfrontiers64512..65536,128visible raw+512selected. This is notuniversal128Kworking-set behavior orproductionadmission.

Alreadyretained EAread pass (`attention-dense-overlap/ea/summary.json`) reports pack302.0MB,QK1306.8MB,softmax335.6MB,PV1271.6MB (3.216GBtotal). These are external-L2requestbytes, notphysicalDDR. PlannedGCEAread/write capture is needed downstream. Preserveofficialcounterunits/rawvalues; a name containingDRAMdoesnotaloneestablishphysicalDDRscope. Do notsumarbitrarycounterreplays orprofilerperturbeddurationsasproductionbandwidth.

## What can overlap

WithinQK, nextK64rawQ/Kpackets canloadbeforerunningcurrentWMMA; the qualifiedprefetchcontrol alreadytestedthis andgaveonly~1.5%fullattentiongain. SelectedIDsarequeryconstant andcanhoist. LDSK16fragmentdeliverystillmostlyjustintime; nextfragmentpipelinecostsregisters andpriorjouter/REGcontrolsweremodestnegative/smallpositive. No newtuningproposed.

Across64keychunks, scoresareindependentuntilfullsoftmaxmax/sum; QKCTAsalreadyexecuteindependently. Softmaxcannotpublishfinalprobabilitiesbeforeall640scoresand sinkareavailable. PVcanparallelize8dimensiontilesafterprobabilities; outputnormalization/inverseRoPEthenmustfinishbeforeoutputprojection. Extra globalprefetchbeforethisbarrierdoesnotremove dependency, andmanualDDR→L3warming addsrequests/owners unlessreuse is proven.

Acrossmembers, memberBprojection mayoverlapmemberAattention mathematically, butexistingexactdualstreamcontrol measured~1.005× because actualkernelsinterfered/co-residedpoorly. CurrentengineONEsharedphasearena/MAXownership prohibitsconcurrentborrowers: independentowners+newSUMadmissionwouldberequired. Indexersharekeytileacross32queries andallheads; nexttileprefetchmustpreservecausalfrontier andoperandlifetime. No existingevidence supportslargeengineoverlapgain merelyfromlowaveragewholewallGB/s.


Correction: actualprofileindexervariant `<true,false,false>` does NOT retainBfragmentsacrossheads. Correct22.276TBsourcepayload replaces4.363–8.038TBhypotheticalcachedrange. `stage-budget.json` nowusesactual388B/pair. Semanticuniquepayloaddoesnotincludehardwarefragmentreplication, masksorweights; noDDRclaim.

## Actual GCEA82453, frozen2048case

Verified four selecteddispatches fromtraceCSV: sharedsoftmax5,sharedPV6,preservedbaselinepack8,preservedbaselineQK9. Selectedfirstoccurrencesarefromidentical-dataoracleiterations, notonecontiguouspipelineinterval. Alloraclescompletednormally; originalfixtureunchanged. RawcountervaluesandinputCSVhashes retainedin `attention-GCEA.json`; verified32B/request-sizeunit conversion.

|Pass|GCEAreadMB|GCEAwriteMB|Profiledcounterdurationms|
|---|---:|---:|---:|
|Pack|302.009|133.688|2.389|
|QK|1298.136|337.301|14.555|
|Softmax|335.556|167.702|4.550|
|PV|1273.564|267.709|11.612|

Total3.209GBread+0.906GBwrite=4.116GBdownstreamrequests per2048case (~2.010MB/query). These counts are muchbelow some rawtileload models because cachepaths/coalescingmatter. They are not automaticallyphysicalDDRtransactions, nor canone65536backing/particularselectionfixtureextrapolateexactfullmodelhistorytraffic. Profilerperturbeddurationsarenotproductiontimings. Scores/probabilitywritesmatchtheir~335.5/167.8MBlogicalowners; outputwrite~268MB andQpackwrite~134MBarealsoexplicit. No newmemorybandwidthceilingclaim.
