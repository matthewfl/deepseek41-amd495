# Actual raw-WMMA ATT cadence and canonical stage tails

ONE approved no-build capture of immutable numerical-only binary42398415c907bee0d78a3e3e7fbebf9013c2a7485d531223af48ee7474d8578a. GDB→qualifiedSDKexec→binary returned0/normalexit, inferior563181. Exact`^void operand_ring<16>\(` filter, matchingordinal1: mappingprobe dispatch2 excluded, actualring dispatch4 selected. Newpayload/dumpdir preserved oldartifacts. Actual4096Bpayload b36eb7b0…; full10MiBoutput andoldreference bitmatch prior numericaldump, mapping/finite/input/DSOpins pass. This is repeatability only; CPUarithmetic gate remains FAILED as prior receipts. No productionchanges or additionalrun.

Trace8,471,072B within64MiB budget; no overflow/error reported. All8observedWGP1/SIMD0waves accepted by entry0x2100/end0x3fec, samecodeobject, s_endpgm and32768WMMA each (262144total). All16recorded targetoccupancy events match those8lifetimes. Capturedcodeobject .text8940B SHA31901c9b… and.note2032B SHA9654f7bf… byteequal frozen. numinsts/numstitched equality is onlysanity: cachedwriter duplicatesonefield. These checks establish complete observedwaves, not independent global-event completeness. Canonicalfull/bypass eachhave16observedcompletewaves×5120WMMA.

Alltiming uses EXACT same predicate: successfulissue=`first_attempt_time+stall`; opcode`v_wmma_`. Aggregate sortedconsecutiveWMMA deltas and perwaveconsecutiveWMMA deltas are separate. A third distribution records eachWMMA→nextdecodedinstruction ofsamewave. metadatafrequency0 remains: rawshader ticks are not calibratedphysicalcycles/ns. Raw is cold/singlecall207VGPR versus oldercanonical253VGPR; LDS55296 both, max4observedresidentwaves each. No WGPwide/globalbusy, physicalroof, latency orserving gain claim.

| Pooled WMMA delta rawticks | Median | P90 | P99 |
|---|---:|---:|---:|
| Actual raw |17|17|17|
| Canonical full |17|46|162|
| Weight bypass |17|35|118|

Restricting to intervals with exactly4recordedresidentwaves AND all4between their ownfirst/lastWMMA gives raw17/17/17 (max18); full17/46/162 (max49016); bypass17/35/117 (max1527). Thus canonical retains raw's observedmedian burstspacing, with extra pacingtails; a universal hardwarelimit is not established. Different VGPR/population, dispatchlength, datahistory andclockcontext prevent attributing crossrun tickratio directly towall.

WMMA first→last sampled envelope identity, uniformly excludes entrybeforefirstWMMA/epilogueafterlastWMMA, but includes cohorttransitions inside envelope:

| Trace | NWMMA | Envelope |17×(N−1)|Positiveexcess max(delta−17,0)|Deficit max(17−delta,0)|
|---|---:|---:|---:|---:|---:|
| Raw |262144|4525210|4456431|74269|5490|
| Full |81920|4008124|1392623|2807832|192331|
| Bypass |81920|2509353|1392623|1255212|138482|

Envelope=baseline+positiveexcess−deficit is arithmetic accounting of this sampledSIMD's WMMA issueenvelope, NOT wallutilization or a deployablegain budget. Raw's66882tick largestgap is cohortturnover (66865excess). Rawmatching4residentcore has no comparablelonggap.

Perwave previousWMMA zero-basedordinal classes disambiguatePC0xb8fc→0xb814: `%64==63` isK64stageboundary; else `%16==15` K16-onlyboundary; else within16WMMAgroup. PCedgealone does not identifyK64. Pooledentries annotate BOTHwaveIDs+ordinals; no perwave stalltotals are summed into deviceutilization.

| Perwave gap median ticks | Within16 | K16-only | K64stage |
|---|---:|---:|---:|
| Raw |51|68|102|
| Full |45|430|6051.5|
| Bypass |51|467|1420|

Full K64stage P90/P99=8267.7/16999.79; bypass2025.6/2573.4; raw187/323. Fulltails are not solelycohortturnover. Among pooledgaps>1000 with SAMEfourresidentlifetimes spanninggap,315have allfour NEXTWMMAordinalsmod64=0 andsameKstage (1501321excess ticks),47allfourstagefrontiers atdifferentKindices(184662excess). Only3nonstable/cohortgaps(161453excess) plusonepartlyfinishedcase. Bypass196stablegaps allfouratSAMEK64frontier(223697excess),3cohortgaps154676excess. This is phasecoherence of nextmatrixwork on observedSIMD0, not proof allWGPwaves simultaneously atbarrier or identicalhardwarewait.

Largestfullstable4gap49016ticks: slots0/1 nextstage66, slots2/3nextstage67. Individual preissue waits overlappingit:0xb3d4 `s_waitcnt vmcnt(0)` 47241/47250ticks,0xbfbc `s_waitcnt vmcnt(3)`46983/46976ticks. Do notsum them. Largestbypassstablegap1527ticks has only108–180tick individual LGKMwaitoverlaps at0xb6e0/0xb2dc; remaininginterval includes actualcontrol/LDS/VALU/barrierissues, so entiregap is not calledmemoryidle.

NextWMMA0xb814 accounts for2009563 of fullpositiveexcess and570018ofbypass; intervening successfullyissuedinstruction counts/VMEM/LDS/barrier/registerclasses are inanalysis, not assignedcausalcycles. Both stageboundarypublication andK16fragmentreplenishment remain visible underbypass. Existing raw32/earlylookup/LDSdelivery negatives remain relevant. The subsequent [local-fence producer/consumer ring](../iq2-gu-local-fence/README.md) is a measured ring-specificnegative (~6.37ms versus4.9–5ms canonical), not evidence allcanonicalbarriervariants were tested. The earlier lds-local-fence-audit itself was compileonly. No randomdelay/stagger, tilingor schedulingrewrite is proposed fromthese counts.

Reproduce offline: bench/analyze_actual_raw_wmma_att.py andexisting bench/count_complete_att_instructions.py. Capturelauncher bench/run_actual_raw_wmma_att.py refusesexistingoutput/newattempt, verifiesproviderhashes, sharedflock/GDB120stimeout, records exactcommands. Rawcacheartifact ~/.cache/ds41-runs/raw-wmma-actual-att-v1 retainsATT/codeobjects/allwaveJSON, outputs andhashes; capture-hashes.json pins allfiles. Canonical comparison inputs remain ~/.cache/ds41-runs/iq2-weight-reuse-runtime-att-v2/capture.
