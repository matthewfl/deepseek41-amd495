# True-F32 HC pipeline: current budget, dead work, and larger control

Source/current-profile audit only; no implementation/build/GPU. Current finalized fourfresh128K run450.374950TPS/1164.114477s, not the old388TPSrun. Need639.826477s saving to1000. Exactclass counts/timings preservedinbudget.json.

|HC stage|Current seconds|Scope|
|---|---:|---|
|F32mix M24×N2048×K20480|35.068491|10704calls; scalarF32GEMM family, tailsvary|
|HCpost vec4|16.923034|10440calls|
|HCcollapse|10.523892|10768calls|
|HCpre working mix|9.583747|10688calls; dead working region in staggeredprefillgraph|
|Sinkhorn/split|2.532633|10688calls|
|UnweightedRMS1024 class|19.863787|11282calls; HCinputnorm is a SUBSET, Engram/othernormsalso present|

HCkernels39.565928+F32mix35.068491=74.634418s. IncludingallunweightedRMSclass givesconservative94.498205s (~8.12%wall), not the639.8sgap. Even2×thisentireupperclass saves47.249s, nothundreds. Allothernormalizations/HCrelatedcopies haveadditionalwork, but assigningall27.869snorm+30.019scopy toHC wouldoverstateit. SelectedoldactualHCpre packets establish~1.8ms inputRMS,3.1–3.4msF32mix,.23ms split,.9ms preworkingmix plus~1mscollapse; these are oldselectedphase timings, notnewpercallaverages.

## Actual graph and F32 requirements

`ds4_define_prefill_hc_pre` graph.cpp8257+: inputR F32[20480,T]→RMS_NORM→MUL_MAT(fn F32[20480,24])→HCpre split. HCstaggered workinginput isseparately`collapse(R,prev_pre)`, notHCpre'sownworkingmix. HCpost usespreviouscanonicalR, F32blockout[5120,T], split[24,T] towritefourF32HCplanes. Nextpre reads thoseplanes forRMS/mix andcollapse. `ds4-hc.cu:398` uses explicitmultiply/FMA forpost; collapseat631 usescontractionoff `(v0+v2)+(v1+v3)`; norm.cu uses1024thread mapping `col=tid+j*1024`, squaredpartialsum/block_reduce, then separatelyroundedF32 `scale*x[col]`.

Existing `ggml_cuda_try_ds4_hc_boundary` atggml-cuda.cu6463+ isNOTdropin: explicitlyrequiresfn F16, smallT<=MMVF_MAX_BATCH_SIZE, halfaccumMMVF andtheexactsmallgraphpattern. Currentfn F32/T2048 librarySGEMM cannotbe replacedwithit orwithBF16/TF32. `mmf.cuh` AMDWMMA pathacceptshalf2/BF16pairs, not anexistingtrueF32tileengine. Factoringnormalizationscale outside thedot (`scale*(W*R)`) changesnormalizedelementrounding andis forbidden.

## Proven redundant pass; low-risk but modest

In staggeredpre, graphbuilderstillconstructsprepacked[working5120+split24]. Itsworking5120values arenotconsumed: hiddenstate usesseparatecollapsewithPREVIOUSprecoefficients; onlypre'ssplit24view/CONTisread. Backendmode0 alwayslaunches`pre_split` then`pre_mix` forT>=64. ThelatterreadsallR andwritesunusedworking5120. Wholecurrentclass9.583747s (.82%wall) is a realelisiontarget, not a changedmathoptimization.

A laterGGMLoptimizer canproveallpre-rootconsumersaresplitviewsatbyteoffset5120*4 withnoOUTPUT/directworkingreader, andskippre_mix. Existingpre_splitkernel'sn_embdargument isonlydestinationoffset: n_embd0/dststride24 couldwritecontiguoussplitdirectlyifoptimizeralsoconsumesknownview+CONT; otherwisekeepidenticalpackedlayout andonlyskiptheunusedpass. Mustretainalias/use-count/outputguards andfallbackfornonstaggered/otherreaders. No newkernel needed, but rootexplicitlydeferredthis9sfixpendingbudget; noneimplemented.

## One larger complete-boundary control design

Fuse **HCpost→nextcollapse→HCinputRMS**, while preservingallF32boundaries andleavingtrueF32mixGEMM unchanged. One1024threadCTA/tokencomputesfiveembeddingcolumns/thread, fourpostF32values/column, retain20namedF32registervalues. WritecanonicalfourHCplanes; computeexactcollapseusingtheexistingmultiply/addtree; accumulatepostR squares inEXACTexistingnorm order houter/5columninner (equivalentcol=tid+j*1024), reuseblock_reduce/rsqrt; writeseparatelyroundedF32normedR forunchangedSGEMM. DoNOTfusealgebraicallybyapplyingRMSscaleafterthematmul. Sinkhorn andothernormalizations remainunchanged. OutputcanonicalR isneededlater, so its167.772MBwritecannotbesilentlydeleted.

AtT2048, postreadR167.772MB+block41.943MB andwriteR167.772MB; collapse rereadsR167.772MB andwrites41.943MB; RMS rereadsR twice335.544MB andwritesnormalizedR167.772MB. A sharedproducer canavoidroughly503.316MB oflogicalRreadpasses/boundary, keepingrequiredwrites andF32arithmetic. This is a logicalbyte model, not measuredDDR. Savingbytepasses doesnot eliminateall47.310713s currentpost+collapse+normupperclass. Illustrative2×thatclass+deadpre_mix savesatmost33.239104s, yielding~463.61TPS, stillfarbelow1000. NeedwholeHCpipelineactualevents/CPUwall, not isolatednormspeed.

### Integration/lifetime blocker

CurrentservingpostfinishandnextpreareSEPARATEgraphs. `deepseek4_finish_adaptive_prefill_layer` fencesFFN/capture, computespost, publishescanonicalR andretireablegrapharenas. NextHCpre'sborrowedinput is a plainexternalF32tensor; previouspostnodeprovenance isgone. A localGGMLoptimizer alonecannotmatch across thatboundary.

Twolegitimateinterfaces toreviewbeforeanyprototypeintegration:

1. HCpostproducesretainednormalizedR+collapsedmemo fornextpre; actualowner/epoch/canonicalRgenerationbound, consumedonce andinvalidatedoncancel/changedinput. At2048, normalizedR167.772MB/member, potentially671.089MBforfourmembersbeforeallnextpreconsumers—NOTallocation-free, actualphaseMAX/retained-ownerunionrequired. It maydestroyadmissionmargin.
2. Keepatypedpendingpost representation(oldR/blockout/split)insideprivatecohort untilnextpreparegraph, thenconstructpost/collapse/RMS/mix inONEgraph foroptimizerfusion. Thisavoidsretainingallnormalizedplanes butdeferscanonicalhandoff; finish/commit/cancellation/featurecapture semantics mustexplicitlyadmitPendingPost andforceflushbeforepublication. It is a transactionchange, notearlyreturn orpretendingcanonicalRalreadywritten. DoNOTrerunFFN/attention.

A model-freecontrol couldfirstbuildcompletepost→collapse→RMS→F32mix→splitgraphs inonecontext, compareeverycanonicalHCvalue, collapsedF32, normalizedF32,24mixvalues/split andsubsequentHCstate againstbaseline. VariedF32weights/inputs, actual2048shape, changedprecoefficients, borrowed/inplacealiascases andallownerscanaries required. Oncemath/resourcepasses, timeentirepipelineincludinganyretainedmemo/copy. It is not yet implemented or proposedasdefault.

## Why not simply fuse RMS with24dots/token

NaiveoneCTA/token retainsnormalizedvalues butlosesN32weightreuse: F32fn1.966MB×2048tokens=4.027GB logicalweightreads instead~125.829MB across64libraryN32tiles. Cachemayhelp butno measuredcachebandwidthproof. Normalizedrow80KiB exceeds64KiBLDS/workgroup, so can'tkeepfullrowonchiptrivially. ExistingvendorGEMM API hasnoinput-normalizationtransform; a properF32tileengine mustnormalizeeachloadedF32valuebeforeFMAandpreservereuse. This is a largernewkernel, not a source-onlyone-lineproducerfusion. ItsdifferentFMAreductionorder also needs numericalqualification; no assumptionofbitexactness withrocBLAS.

Decision: realdeadprepassisprovable; completepost/collapse/RMSproducerhasamaterialHC-componenttrafficopportunity butlimitedglobalceiling andnontrivialownership. No evidenceyetthatHCcanremovehundredsofseconds. Keepthe1000goalbudgethonest anddo not replaceF32arithmeticwithsmallF16fusion.
