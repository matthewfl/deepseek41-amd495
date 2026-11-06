# Default IREE Q_B: dependency result and closure

Offline analysis only. Original capture 44090 completed normally; immutable generated module caccdc98… and numerical/runtime identities were verified by the capture owner. Compare 204 complete IREE waves with 202 complete waves from the retained exact Q_B rocBLAS trace. Every selected wave has 1,280 WMMA; IREE has 80 barriers and rocBLAS 40. These are different dispatches, contexts and recorded overlap populations (peaks 7 versus 2 waves), not paired wave latency or wall-time comparisons. Raw shader ticks have no established conversion to time. The old trace's cutoff warning remains a limitation outside the restricted complete-wave population.

|Mean raw ticks per wave|IREE|Retained rocBLAS|
|---|---:|---:|
|Lifetime|521,306|100,990|
|Entry to first WMMA|16,476|4,417|
|First to last WMMA|457,370|76,687|
|Last WMMA to end|47,459|19,886|
|First global store to end|46,858|19,314|

The IREE post-last-WMMA tail is 9.1% of summed per-wave lifetimes. Deleting that entire tail is not a realizable optimization, and even that descriptive ceiling is insufficient to reverse the complete-operation deficit. Rounding interleaves into the final WMMA stage; the tail is not the whole epilogue. Do not turn these sums into global elapsed time. Scalar stores are therefore not a supported next campaign.

Within IREE's first-to-last-WMMA span, K32 frontier gaps total 75.54 million of 93.30 million raw ticks (81%). They include real packet readiness, LDS publication, synchronization and operand loading, not removable idle. The largest actual wait PC is 7,808, `s_waitcnt vmcnt(7)`, after the final current-stage WMMA and a retire barrier, immediately before `ds_store_2addr_b64` of v214:217. Its preissue field averages 163,158 ticks per full wave (31.3% of mean lifetime), spread across 39 occurrences. This is a memory readiness gate, not evidence that the barrier instruction itself consumes that amount. Other prominent waits precede LDS operand consumers. Exact contexts are in phase-summary.json.

The first future packet load into v214:217 issues before 32 current-stage WMMA and two barriers. Across 7,956 occurrences, median load-issue to wait-attempt distance is 5,029 ticks, followed by 3,542 additional preissue-wait ticks. The corresponding retained rocBLAS packet into v200:203 issues only 43 ticks before its wait, with no intervening WMMA or barrier; median extra wait is 85 ticks. This directly contradicts a claim that rocBLAS wins by giving that packet a longer in-wave arithmetic lead. Different request locality, cache/backing and concurrency remain unresolved. It does not measure a physical memory latency ratio.

IREE reuses the same single A/B LDS planes each K32 step. Its post-MMA barrier protects write-after-read reuse; the next pre-MMA barrier publishes the new operands. A second LDS bank could move publication relative to current computation, but would raise LDS from 18,432 B to about 36,864 B and change residency/scheduling. The current trace does not prove that removing a barrier would make the first packet ready sooner. Existing default two-stage register lookahead already issues it before the current 32 WMMA. No double-buffer or extra-prefetch variant is proposed.

**Decision: close this default control.** The authoritative unprofiled comparison is approximately 7.10 ms rocBLAS versus 11.80 ms IREE. Passing the required 1.20× component gate would need roughly 5.91 ms, about a 50% reduction from IREE's default. No measured exclusive removable region or concrete safe scheduling change supports that gain. The large frontier span is a useful dependency location, not such a bound. Broader compiler delivery remains a possible research direction, but this result supplies no qualified engine integration, tuning sweep or whole-server forecast.

Reproduce with `bench/analyze_iree_qb_att_phases.py` and `bench/analyze_iree_qb_prefetch_distance.py`. Full per-wave records remain in the capture artifact; phase-summary.json pins their hash. No further GPU run, build or variant occurred.
