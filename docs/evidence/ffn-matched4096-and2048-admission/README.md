# Correct FFN comparison scope and safe2048 configuration retry

Source-only audit; no new build/GPU/model run or admission change.

## Actual4096 shape largely explains the apparent throughput gap

Realprofile `ds41-benchmarks/prefill1600/cohort1024-metadata-profile-v1`, frozen
source88b127f, four1024rowmembers/4096packed, configured401408/fourslots. Routed
FFN/prep75.900s comprises compactGU35.0672/down22.3021/native15.014/prep3.52;
~607TF useful routed dots gives~8TF/s. This cannot be compared directly with
uniform8192packedfixture~14.6TF/s as an unexplained allocator/kernel gap.

Useful routedFFN formula, excluding shared/dense/activation/codec overhead:
`tokens * routes6 * matrices3 * 2 * D5120 * H2304`.
At4096tokens this is1,739,461,754,880FLOPs. Matched4096mixed48native fixture:

| Roster | Whole captured operator ms | Useful TF/s |
|---|---:|---:|
|uniform|167.407745|10.3906|
|hot|224.510590|7.7478|
|disjoint|168.645874|10.3143|

Evidence `../compact-vmm-measured/results.json`,48-malloc; fullpipeline includes
routinggroupbuild/edgeconversions/GLU/down/combine, noRMSnorm/router/sharedGEMMs.
The realprofile75.9s/358bulkops≈212ms/op is already near this224.5ms hotfixture.
Not exactsamework: realops have tails, layer-specificrosters/nativeformats,
realvalues, productionnativehostallocation and17.68%committednative routes;
fixtureuniformnativefraction12.5%,hot~33.3%. No exacthistogrammatch is claimed.

SDKtrace corroborates shape: BIGGU gridX4608=18blocks*256threads,
307calls gridY577 and34calls576;17remainingcalls have smallergrids. With
`big_tiles=floor(6*tokens/128)+384+1`,Y577 describes4096sizebound, NOT577active
groups. SmallGU gridX9216=36blocks*256, Y769=2*384+1 for ALL358calls.
Full/nearfull BIGGU shapes account20.6047/21.1351s ofBIGGUtime. BIGGU21.1351s
andSMALLGU13.9321s demonstrate bothclassesactive; fixedcapacity grids cannot
reconstructactualroutehistograms or countliveexperts. DescriptorUINT32_MAX
sentinels returnearly. Source mmb_build_desc2 classifiescounts, not launchshape.
Currentdefaultthreshold65 selectsBN128 for65+counts, BN64for<=64; aBN128
environment geometry setting is not a128route classification threshold.

ExistingSDKCSV records no routerIDs/bounds payload; finalmetrics retain only
aggregate route/native counts, not perband/perlayerhistograms. They cannot
recover exact routeorders or streamcorrelation. A future boundedcapture should
save selected bulkop IDs (4096*6*4=98,304B) +384formatbytes andlayer/band/member
manifest afterexistingcompletionfence. Fixture can replay these IDs without
loadingmodel or preservingactivationvalues for a histogram/performanceproxy.
Histogramalone suffices forpadding/descriptordistribution but loses query-row
locality; IDs preserveit. Sampling449records cannotreconstructallroutecounts.
Do not labelsyntheticfittedhistogram actualcapture. Existing productionVMM
versusmalloc4096probe found no largeallocatorgap; nativeallocation remainsseparate.

## Existing2048 admission may now fit without any code refactor

Priorrefusal `single-context-cohort2048-v1/server.log:37–41` alreadyselected
existingqualifiedcohort2048profile, thenfailedfullresidentbaseline admission:
executionfloor14,501,076,992B, configured401408/fourslots. Its firsttopology
sample was191,672,684,544B; the finalcomputedrefusalrequired/headroom was not
printed, so exacthistoricalshortfall cannot be reconstructed.

CurrentPAD8screen `cohort1024-pad8-screen-v1/server.log:37–44` selected1024:
floor11,676,667,904B, fixedworkspace5,235,064,832B, resultingbank16,911,732,736B;
printed available178.990GiB/required175.881GiB.2048floor delta is exactly
2,824,409,088B=2.630435944GiB. Assuming otherledgerterms unchanged,2048required
is approximately178.5114GiB, leaving~0.4786GiB at that CURRENTsample, not a new
admissionreceipt. Its bank would19,736,141,824B, bank+8GiBguard28,326,076,416B.
PAD8firstsample192,189,059,072B exceedsprior2048firstsampleby516,374,528B.

Therefore prioritize existing`--chunk2048` configuration retry AFTERcurrentrun,
retainingallnumericsettings,capacity401408,fourslots,fullcompactbaseline and8GiB
hostguard. Freshstartup andpostuploadphysicalreadmission must BOTH pass; a
halfGiBestimatedmargin is fragile and not permissiontobypassfailure. No lifetime
refactor needed to attemptalreadyqualifiedconfig. Distinguish ordinaryAR2048
17,542,787,072Bfloor andoldcohortmetadata819,879,936B receipts fromcurrent
cohort2048metadata467,558,400B/floor14,501,076,992B.

FFNscratchalone is not obviously the2048admissionlever: older2048ownerproof has
packedFFN3,332,468,736B below serialattention3,849,904,128B, withsharedphaseMAX
alreadyimplemented. ReducingGU/downscratch would not shrinkthismax untilit
crossesattention, so no claimedfloorcredit or newlifetimeimplementation here.
