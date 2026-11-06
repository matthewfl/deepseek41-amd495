# Actual route snapshots: useful versus issued matrix work

CPU/source only.85validselected histograms from four128k-reuse-diagnostic-v1, explicitactualprefix131071, hashes retained. These represent selectedbands/layers, **not fullprofile routecensus** or proof of consecutivecohort reuse. Source mmb-ds41-bulk.cuh dispatchesBIGBN128/SMALLBN64 withthreshold65; compactGU BM128BIG/BM64SMALL,compactdownBM128both,nativeBM64both. All wrappers instantiate mmb_tile_gemm(_glu) withTAIL=true. jact suppressesWMMA forqueryfragments whose16rowstart is beyondcount. Thus executedmatrixrows/expert=16ceil(Q/16), notBNceil(Q/BN). H2304,D5120 divideall64/128channeltiles;K5120/2304 divide64, so channel/Kpaddingzero.

|Format|Useful routed rows|Issued16row equivalents|Issued/useful|Avoidable fraction of issued|BNreserved/useful (**notWMMA**) |
|---|---:|---:|---:|---:|---:|
|compactIQ2/Q2|2,872,707|3,072,640|1.06960|6.5069%|1.39890|
|nativeFP4|815,805|820,240|1.00544|.5407%|1.04574|

PairedGU usefulFLOPs=4DHΣQ;down=2DHΣQ. IssuedreplaceQwith16ceil(Q/16). Mpadding0 forboth. ReceiptcontainsrawintegerFLOPs, classesandcounts; noall-gridCTAactivity assumption. Mixedformat/sentinelblocks returnbeforemath.

Combined issued/useful=1.05541,5.2497%issuedwaste. Therefore selectedroutepaddingcannotexplain16.58uniformTF/s versus10.31actualTF/s (~1.608×). Ifall436sFFN time scaledwiththismatrixpadding (unrealisticcodec/quantize/launchcostignored), removingitwouldsaveonly~22.9s andraiseusefulrate~10.88TF/s—not16.58. Applyingselectedhistproportiontoallrunisillustration,notmeasuredwholeprofileattribution. Underfilledexperttiles stillpayfulldecode/staging/launchcost evenwhenskippedWMMA reducesissuedarithmetic; distinguish thiscodecutilizationissuefrommatrixpadding.

## Larger cohorts and existing evidence

Current four2048members alreadypack8192tokens/49152routes atoneFFN. Changingmember4096wouldpack16384 butkeepsBN128; itdoesnotautomaticallyshareoneexpertweightdecodeacross256rows. A CPUproxy merging **twoidentical** observedhistcalls givescompactdescriptorvisits76094→59091,22.34%reduction;native13330→13047,2.12%. Thisisnotobservedadjacentchunkpairing, anddescriptorcountsarenotcodec-timeweights (SMALL/BIGdifferentkernels). Smallcompactexpertsmostlybenefit; hotnativealreadyreuseswell. Actualmatrixfragmentpaddingcanimproveonlythesmallfractionsabove.

Prior prefill-16384-mixed-and-stages-2026-11-04:packed16384uniform475.645ms vspriorpacked8192235.884 (~linear);disjoint527.404vs269.193 (~linear);hot611.909vs354.541 yields~1.159×throughput crossrun. Its1.355–1.414×figurescomparefourindependent4096callsagainstone16384, **not incremental8192→16384**. CodecstillBN128. Differentoldnative/compactlibraries andsyntheticrosters limittransferability; no newGPUtest justifiedbycallingthat2×.

Memorycohort-arena-2048-4096 diagnostic:4096sharedmax5,238,865,920B,hypotheticalfloor17,670,944,768B,conservative20,063,696,896B;4096productionguardremainsclosed andfamilycoverageincomplete. Macrobandattention2048/FFN16384wouldalso retaintwicecollapsed/HCresidual/split/Engram/journalowners,holdmixedversionleaseandadvanceattention/compressorchronologicallyexactlyonce. Existing docs/design/prefill-ffn-macrobands-attention-tiles.md detailsnecessarytransaction/cancellation/featurehandoff. Cannotmergesame-streamchronologicaltilesfreelyorreusecurrent2048ownersasifpersistent.

Decision: no>25%avoidable **issuedWMMA** work demonstrated;no newmacroband/GPUproposal. A futurecodec-utilizationstudyneedsactualadjacenthistogramsandcodec-weightedstagecost,notBNpaddingtreatedasWMMA. Existingwideroperatorcontrolandmemoryboundsdo notsupportmajorwholeenginegainfromcohortwideningalone.
