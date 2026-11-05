# Expert dot padding: exact source formula and conservative128K bound

Source/existing-artifact-only audit; no GPU/build. This closes the hypothesis that useful~9TF/s could hide~40TF/s of BN64/128-padded WMMA arithmetic on the current production path. Other instruction inefficiency remains open.

## Exact work, conditional on a real roster

Let q[e] be `bounds[e+1]-bounds[e]`, format[e] the active leased table entry, and B[e]=128 for q>=threshold65, otherwise64. `mmb_build_desc2` (mmb.cu881+) emits ceil(q/B) valid descriptors and fills capacity with UINT32_MAX. Every routed kernel first returns on sentinel and wrongformat (compact16/native4), then missingpointers zero outputs without WMMA. Fullreserved launchgrid is NOT activeCTA count.

For a valid descriptor j, n[e,j]=min(B,q-jB). Both GU and down invoke TAIL=true. `jact[j] = (waveN*WTN+j*16)<n_cols` at mmb.cu319 and645 guards the WMMA loop itself, not only its stores. Whole16-query fragments pastthetail are skipped. Therefore active query rows are

```
p[e,j] = 16*ceil(n[e,j]/16)
P[e] = sum_j p[e,j] = 16*ceil(q[e]/16)
```

because64/128 are16multiples. It is incorrect to substitute B*ceil(q/B). D5120 and H2304 are multiplesof64/128 and K16/K64, so no M/K dot padding on these matrices.

For each expert with supportedformat and completepayload:

- Useful GU=4DHq; down=2DHq; total=6DHq.
- Issued GU=4DHP; down=2DHP; total=6DHP.
- Native/compact have the SAME active16-query fragment dot formula, despite differentdecode and BMchannels. Hardware WMMAcount=(GU+down issuedFLOPs)/8192 for BF16WMMA16×16×16.
- CompactBIG GU BM128 =>18channelCTAs/descriptor; SMALL BM64=>36. Compactdown BM128=>40 bothclasses. NativeGU BM64=>36, nativedownBM64=>80 bothclasses. Count only descriptorswhoseformat/payload matches. Tilepolicy changesdescriptor/decode coverage; they do not bythemselves reduceP16 arithmetic.

Source: mmb-ds41-bulk.cuh52–111/195–230, mmb.cu475–501/775–800/881+, jactguarded WMMA loops. Native4 wrappers instantiate the same tiled helpers with WTYPE-4, TAILtrue. DS41paired K16 short-A loop retains jact guards. BM is outputchannels; BN is routed-query rows, not the reverse.

## What existing evidence proves

The retained actual early layer8/position2048 snapshot has8192tokens/49152routes,281activeexperts and ALLcompact16. Existing analyzer/receipt at `actual-prefill-roster/actual-layer8-position2048.json`:427BIG+134SMALL valid descriptors,51504 active16rows, paddingfactor1.0478515625. Useful3.478923510TF vs issued3.645395436TF,4.785% extra dot arithmetic. Histograms have substantial hotexperts; this is not uniform128roster. It is oneearlyband, not a late/full128K native-mix census. Existing model-free actualroster fixtures preserve thesecounts; they cannot invent missinglatehistograms or actualversionweights.

Full128K profile has1305bulkoperators (one each ofBIG/SMALL GU/down/native class percall; nativehidden/input/combine corroboratecallcount). Final journal routeobservations63654890 include othercommittedwork/finaldecode, so are an upperboundR on bulk routes, not an exactbulk denominator. Eachpositiveexpert incurs atmost15paddingrows percall. Thus, independentofunknownhistograms/formats:

```
P_bulk <= R_bulk + 15*384*1305
       <= 63,654,890 + 7,516,800
issued_bulk_dot <= 6*5120*2304*71,171,690
                = 5.0374525059072 PF
```

The observation-derived useful proxy is4.5054218207232PF; conservativeissued bound is only1.11809times thatproxy, not4times. Divide theupperbound by routedfamily468.767746748s gives10.746TF/s, not40TF/s. This normalizes a deliberately generous arithmeticbound by actualfamilytime; it does not claim every familyinterval performsWMMA or actualissuedrate exactly10.746. Tiny tails can have highlocalpaddingfactors but cannot evade thisglobaladditivebound. Nullpayload/sentinel/wrongformat work onlyreduces issuedarithmetic. Non-dot decode, softwareBF16round, activation, routing, cache/LDSdelivery, barriers and instructionissue are NOT included in this dot count and remain possible costs.

## Missing census and smallest useful capture

The full128K run deliberately disabled rosterdump. Cumulative total/native counters do notretain perexpertcounts or percallformat. Kernelgrids are descriptorcapacity; no exactactive issuedcensus can be recovered from them. HardwareWMMAcounters on a knownsingle kernel can corroborate a boundedfixture, not retroactively classify everyfullrun's routes.

Existing `PrefillRosterSnapshot::prepare` at prefill_roster_snapshot.h61 hardcodesfourmembers/layer8/position>=2048/rows>=8000, with a processwidefirstclaim. It already exports ids,formats,bounds,BIG/SMALL descriptors pluslarge input/maps afterholdingactualactivelease andfencing. Merely enablingit again capturesanotherfirsteligibleearlyband, notmiddle/late. The smallestfuture diagnostic is a separatelyscoped **metadata-only** copy ofbounds[385],formats[384], policy/epoch/layer/position/rows and validpayloadpresence bits at nominatedearly/mid/late layerbands underthatlease; about2KiB/sample, noBF16activation/weightownerexport needed forpadding arithmetic. Validate q>=0,sumq=rows*6, format4/16, canonicallease/epoch and derivevaliddescriptors offline. A minoritysample can establishrepresentativepadding, notwholeprofileexactness; exactcensus requires thissmallmetadata for EVERYbulkcall (~fewMiBtotal), and itsnewreadback/fence overhead mustbe reported. Do notblockorchange adaptivepublication semantics; existingcapture boundaryalreadyfences, so reuseit iflaterapproved. No hookchange/launch is implemented by this audit.

Decision: padding/repacking is not a supported2× arithmeticlever here. Retain encodedweight/decode-repeat and operanddelivery evidence separately; reducingdescriptorcount can savecodec/loads evenwhenP16issuedFLOPsunchanged. Do notlabelthat as eliminatedBNpadding.
