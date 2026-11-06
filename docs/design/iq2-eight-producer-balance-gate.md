# Eight-producer balance: source/resource gate only

Completed consumer-B ATT is792e52ca. Its consumers spend7.95M overlapping timeline units in GUready polling, while four producerwaves each decodefour channel-row groups/packet. This specifically motivates examining more producerwaves; it is not evidence that every ring architecture must fail. No8producer/8consumer control was previously qualified. This document contains no build/GPU result and does not call the candidate a measured regression.

A fixed512threadCTA has eight producers and eight consumers (16wave32waves). Producer row mapping changes from`ptid/4 + ri*32,ri0..3` to`ptid/4 + ri*64,ri0..1`. Eachwave performs roughly half the channel decode/load/store work, while totalcanonicalcodec work perCTA and totalweightbytes stay unchanged. GU arrival threshold becomes8×generation; consumerretire remains8. B exchange remains consumerowned. Same2GU+2Bpayloadbanks pluscounters61,484B. Integerprotocol must explicitly qualify arrivaltransitivity/tails/delays/abort before anymath. K16order/outputs unchanged.512threads is below the retained1024threaddevice limit, but actual compiler metadata remains necessary.

The main concern is resident work, not LDS capacity. Current consumer-B math204logicalVGPR rounds to216allocated under retained gfx1151 allocationgranularity24. Its unchanged consumerbranch already drives that live register population; halving producer decode arrays does not promise reduction of the consumer maximum. Existing WGPmode bound uses fourSIMDs/WGP,1536wave32VGPRs/SIMD,128KiB LDS/WGP.

|Theoretical upper-bound comparison|4prod+8cons|8prod+8cons|
|---|---:|---:|
|Waves/CTA|12|16|
|At216allocated,registers/SIMD for1CTA|648|864|
|At216allocated,registers/SIMD for2CTAs|1296|1728|
|TwoCTA LDS bytes|122968|122968|
|Registerbound permits2CTAs|yes|no|
|Producerwaves if bound achieved|8|8|
|Consumerwaves if bound achieved|16|8|

This is a legal-resource bound, **not observed occupancy or proof of CTA placement**. Two16waveCTAs need allocation<=192 (8waves/SIMD×192=1536). Current204logical/216allocated does not meet it, and no registerclamp/spill workaround is proposed. If onlyoneoldCTAactuallyran, doublingproducerscould shortenGUready latency; iftwooldCTAsran, totalresidentproducerwavesmaynotincrease whileconsumerresidencyhalves. ATTselectedSIMDwavecounts alone do not resolve that occupancy premise.

Decision: source mechanism is distinct and profilemotivated, but no reliable expectation of a largegain survives this resourcebudget without actualresidency evidence or compilerproof<=192allocation. Do not silently reinterpretthis as testednegative; retain as unmeasured balancehypothesis. No8/12/16sweep, geometrychange or productionintegration. Current servingconfirmation and integrated improvements takepriority over another speculative compile/control. If parent later prioritizes onebalancecontrol, firstintegerprotocol then unforcedresourcegate must determine actualconsumermax before anytiming; compare completeoperation, not just shortenedproducerwaits.

## Consumer ISA lifetime follow-up (CPU-only)

Actual qualified consumer-B loop uses v0:127 for128 accumulatorwords; v128:159 forfour Bfragments(32words); v160:175 forone currentG/Ufragmentpair(16words); v176:183 fornextuniqueBpacket(8words); v184:203 retainaddress/protocol state(20words). This exactly accounts for204logicalregisters at the observed peak. NextBloads0x2e64/0x2e6c intentionally remainlive across currentWMMA. CurrentG/Uloadsat0x2efc..0x2f20 occupyonlyone i-group; second-group loads0x2f7c..0x2f94 reuse those registers. Allfour current Bfragments are retained to reuse acrossbothi-groups. No extra futureG/Utile or64fragment-word accidentalhoist analogous to the closed attention compiler issue is present.

A j-outer schedule withbothG/Ugroupsresident needs32GU+8B=40operandwords versuscurrent16GU+32B=48: only8word saving, nominal204→196, still above192allocationthreshold even before compiler effects. A perpair fence alone cannot remove theother Bfragments while preservingtheir later reuse; doingso requires B LDSreloads, abandoning nextBoverlap, or restructuring persistentaddresses/protocol. These are new tradeoffs, not eliminationof demonstrated accidental liveness. No identifiable removable16wordpopulation supports reopening8producer math on compiler-only scheduling evidence. No compilation orGPUexecution performed for this follow-up.
