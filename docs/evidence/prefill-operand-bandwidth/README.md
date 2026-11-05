# Full128K representative operand-payload bandwidth

CPU-only reproducible calculation from hashed `docs/evidence/prefill-dot-budget/{estimate.json,descriptors.json,plan.csv}`. Four131072prompts,1350.421s wall; arithmetic rate388.240tokens/s. Reproduce: `python3 bench/estimate_prefill_operand_bandwidth.py --budget docs/evidence/prefill-dot-budget --output PRIVATE_RESULT.json`.

|Source-operand proxy|TB, fourstreams|GB/s overobservedwall|
|---|---:|---:|
|Dense representative128×128 BF16tiles|62.503|46.284|
|Attention QK/PV KV|12.765|9.452|
|Attention scores/probabilities,640capacity|11.298|8.366|
|Attention Qpack/queryreload/output|10.429|7.723|
|Indexer actualm32DIRECT_B/uncached/F32queries|22.276|16.495|

Attention total25.542GB/s; correctednonroutedsubtotal88.321GB/s. Addingindependentlysuppliedrouted29.5GB/s gives117.821GB/s; scalingidenticalproxyto1000TPS gives303.47GB/s. Earlier104.557–107.278GB/s total assumedregistercachedkeys and is SUPERSEDED, not actualselectedvariant.

For dense `K,M,N`, model bytes are `2*(K*M*ceil(N/128)+K*N*ceil(M/128)+M*N)`, summed over rolebindings/multiplicity andfourstreams. **128×128is representative, not the actualtile/layout/precision ofevery kernel.** GroupedoutputA, actualrocBLASgeometries, packedsharedFFN and MXFP8/otherweightconversion paths differ. Once-per-binding bookkeeping gives3.214TB, but is NOT physicalminimum or actualprecision traffic.

Attention uses2048B/validquery-keypair:QK512F16values and PV8dimensiontiles collectivelyanother512. Score/probability payload uses64heads×640fixedslots×(4Bscorewrite+4Bread+2Bprobwrite+8×2Bprobread) perquery. QinputF32read+F16Qpackwrite+tenQKqueryloads+F32output adds983040B/query. Earlyrawonly/shorttail fusedfallbacks are not exacttwo-passgeometry; the model is approximate and intentionally reports this qualification.

Actualfullprofilevariant is `ds4_indexer_score_wmma_m32_prefill_kernel<true,false,false>` =DIRECT_B,CACHE_B,F16_Q. Source727/866–869 reloadskeyfragmentsinsideeachof32heads:256B/pairkeys+128B/pairF32query+4Bscore=388B/rectanglepair. Thisis22.276TB,42.487MB/token; weightsadd1B/pair and masks/fragmentreplication/paddingareexcluded. The previous8B/pairkeyterm appliesONLY to hypotheticalCACHE_B orcache-serveduniquekeys, notactualsourceoperandrequests. The4.363–8.038TBcachedmetricsremainexplicitlyhypotheticalinJSON.

**These are logical source-request models, not measuredDDRbytes, cachemisses, physicalbounds, utilization or walltimefractions.** CachecanreduceDDRtraffic, while omitted conversions/copies/selection/normalization/Engramlookup addtraffic. Comparing this proxy with validated245.314GB/s streaming bandwidth does not establish saturation or a throughputceiling.
