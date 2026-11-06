# Compact GU: no demonstrated easy remaining instruction win

Source/retained ATT/closed-control audit only; no build/GPU/newkernel. Reference budget is OLD completedfour128Kprofile: compactGU196.306898s (BIG156.486200,SMALL39.820698), compactdown109.684804s, wall1350.421419s. Newnativepacketloader andoutput-A improvements are outside that profile; do not project unchangedfractions onto thenextservingrun.

## Trace-backed remaining work

CompleteoriginalGU16waves×5120WMMA gives12.5906otherVALU/WMMA versus ordinaryBF16Q_B.76328, with~1LDSloadinstruction/WMMA inboth. Nativeold36.343otherVALU isNOTcurrentpacketizednative. Current compact prefetchedIQ2 decode at mmb.cu609–630 performs8weightpackets/thread/K64 (fourchannelrows×gate/up),64individualF32weightproducts/softwareBF16rounds, plusgrid/sign/addresswork. Everypacket isalreadyoneglobal64bitgridlookup, onebyte signlookup andone128bitLDSstore, proved by completeISA hitclosure in `iq2-existing-packetization`. Scalar-looking j8 source isnot an unvectorized memoryloop.

Topbaseline pre-WMMA waits PC0x519494/0x5195c0 arosefrom nextpacket half-registerpacking. Exactraw32/SROA control removedthesewaits, yet matchedtiming~1.018×/0.9925×, not a substantialwin. Likewiseobservedwavewaitreduction isnot awhole-GUlatencypercentage. OtherVALUcount establishesadditionalinstructionwork but cannotestablishhowmuch overlapsmatrixexecution orwhatregister/LDSdeliverywouldbecomecritical afteritsremoval.

## Ruled-out easy directions

|Direction|Already measured source/ISA evidence|Decision|
|Wider rawcode/grid load orpackeddecodedstore|Compactalready64bitgrid/128bitLDS|No prototypejustified; native'soldscalarproblem isdifferent|
|Earlier compressed/grid/sign prefetch|raw32/earlylookup actualwaitmovement, exactoutputs, no materialwholegain|Closed; no renamedprefetchvariant|
|Persistent/globalBF16expandedweights|Exacthotexpertcontrol slower26–29% excludingexpansion|Not a codec-removal speedpromise|
|Lossless4bit+F32scale/BF16table|Canonicalweight/hidden/finalexact; BF16consumer weightFPmathremoved,456selector/decodeencodingsremain vs704old; no materialwholeFFNwin|No newtable-layout sweep|
|AoSoAaddresspacking|Actualhotrequests~21→6.38GB,packcost~9.4ms, no netwholewin|Trafficreductionalone not throughputproof|
|Register/LDSloopreorder|jouteractualprefetch bitexact/sameresources but~2%slower; sustainedLDS→REGcontrol~1.07×|Not an exposed2×operandfeedfix|
|Moreoccupancy/smallerBM|GenuineBM32resourceceiling doubled, actual4096uniform/hot/mixed slower|Do not calloccupancyuntested|
|LargerBN withoutotherchanges|ActualBN256control closed; newNT512/BK32 requires scopeddecoderrewrite and<=192VGPR for2groups|Not a smallconfig/tilefix|
|Instructioncachecleanup|IFETCHrawratio2.54%full/3.41%preloaded, fasterkernelhigherrelativewait; no dominantfetchstarvationproof|No instructioncache-onlyrewrite|

ThelosslessBF16tablecontrol isparticularlyimportant: sourceestimatedfullK64VALU611incl64WMMA versus840baseline, noF32weightmultiply/convert/RNE. It didnot turnthewholeoperation intoQ_B-like GEMM. Selector/addressinstruction replacement, weighttraffic, occupancy andoperanddelivery matter. Dynamiccomplete-wavecounts andsourceestimatedencodings are different scopes; theirnumbersmustnotbeadded ascyclefractions.

## Two untested ideas considered, neither warrants immediate implementation

1. **In-register three-magnitude sharing:** same32-weightIQ2group isprocessedbyfourlanes (`tid&1`groupselect, `il=(tid&7)>>1`). ComputeBF16(d×8,d×25,d×43)oncepergroup andbroadcast, thenregisterpermuteselectand signXOR for eightoutputs/lane. Thisavoidsa globalexpandedowner, andfinite/signedzeroequivalence iscoveredbypriorCPUproof. But itstillneeds grid/signlookups, at leastfourpairpermutes plusselectors/signpacking perpacket, extra shuffles/livevalues andruntime3-magnitudeconstruction. PriorBF16table's456remainingselector/decodeencodings establishwhyit isNOTan obvious704→0reduction or2×candidate. It isnotimplemented; do not recycle theclosedtableexperimentwithouta netinstruction/resourcebudget materiallybetter thanthatconsumer.

2. **Lowcount routing specialization:** existingrealearlyroster has134q<=64experts carryingonly3458/49152routes (~7%) but134/561Ndescriptorweightdecodes (~23.9%). SMALLGU39.821s is20.3%ofthefullprofileGUtime. Betterlowqexecutionmightavoidinactivewave/codecwork, but P16 WMMApaddingalreadybounded, exactactivationedges remainBF16, and existingq1/GEMVusesdifferentarithmetic/edgecontracts. Even2×ALLSMALLGU savesonly19.91s (~1.47%wall); eliminatingit entirely saves2.95%wall. No unsupported nativepolicy/GEMVsubstitution oranotherBM/BNsweep isjustified as a1000strategy.

## Decision and next evidence

No substantial **easy, untested** GUinstruction/dependencyoptimization is supported bythecurrentevidence. This isnot aclaimthekernelisoptimal orhardwareroof-bound. Furtherworkwouldbe a newdequant/MMAalgorithm witha realresource/instructionbudget, notanothermechanicalpacketization orprefetchedit. Theactualearlyheavyrosteroffersonly22%totaldecodecoverage reduction forheavy-onlyBN256; full128Klate/mixedhistogramsremainunknown, whileP16padding cannot hide4×issuedFLOPs.

Prioritize thecurrentlyrunning productionprofile withnativepacketloader/output-Afix. ReattributeactualcompactGUfraction, nativepromotionmix, phase/APIclosure andphysicalrequestpressure beforechoosinganotheralgorithm. IfcompactGUremainstheprimarygap, require a matchedrealroster/dataset budget and a candidate that removes decoderwork WITHOUT replacingitwithcomparableselectors oraddingexpandedglobaltraffic. Keep fulloperation timing, canonicalBF16hidden/finaloracles, andthe1000target separate. No newcapture/test isproposed bythisclosure.

## Later vendor-coverage correction

The customWTYPE2 rejection above is not the only expansion test. Actual hipBLASLt BF16AB/F32CD with exactIQ2decode+gather+canonicalDS4clamp/SwiGLU/BF16hidden was subsequently matched against production compactGU atQ256/512/1024 and lost3.47x/1.82x/1.49x including all costs; even cachedQ1024 pair+activation lost. See [qualified vendor receipt](../vendor-f32-gu/README.md#matched-canonical-compact-control-closed-no-integration) and [bounded channel/grouped source gate](../../design/compact-gu-post-calibration-decision.md#vendor-bf16-expansion-is-also-already-tested-coverage-correction). Grouped/panel APIs are not empirically exhausted, but their different shape alone does not justify repeating an already negative all-cost architecture.

## Full-tile execution-mask control is also closed

The [full-tile control](../gu-fulltile-control/README.md) already tested removing tail guards from complete 128-route tiles. All 2,359,296 raw F32 gate/up output words matched exactly. The generated code removed 39 EXEC-control instructions per static 16 WMMA instructions, with unchanged 253 VGPR and 55,296-byte LDS allocation, but sustained paired timing improved only 1.02156x (2.797750 to 2.738699 ms). Complete tiles account for 59.33% of BIG tiles in the measured routing histogram. Production partitioning would additionally need metadata and dispatch work. This is not evidence for a large remaining instruction-dispatch opportunity and does not justify repeating the control.
