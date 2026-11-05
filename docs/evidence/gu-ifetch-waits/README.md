# GU instruction-fetch discriminator

One bounded no-build group after graph/FFN windows: session49391 terminal0, lock released, no pending jobs. Maintained eight-expert full0/preloaded1 firstdispatch8/11. All independentBF16/checksum tests passed. ActualSDKgfx1151 definitions: SQ_WAIT_IFETCH SQevent41; ICACHE_HITS/MISSES derived sums supportedgfx1151. No genericgfx10event substitution.

|Counter|Full0|Preloaded1|
|---|---:|---:|
|SQ_WAIT_IFETCH|39764717|32450769|
|SQ_WAVE_CYCLES|1568437072|951411956|
|SQC_ICACHE_HITS_sum|3279143|116715|
|SQC_ICACHE_MISSES_sum|13798|3240|
|Raw IFETCH/wave ratio|2.535%|3.411%|
|Miss/(hit+miss)|0.419%|2.701%|

WAIT_IFETCH description is blank in thisSDK; WAVE_CYCLES is quadcycles. Raw ratio is provided on the requested wavebasis, not independentlycalibrated physicalidle/wallfraction. ICACHE counts are perSQ/perbank,nondeterministic, misses includeuncached requests. Their hitratio is a request statistic, not a latencyfraction.

Full code has many more instructioncachehits, but IFETCHwait signal is modest versus previously measured38.69% raw issuewaiting(full) and51.18%(preloaded), and preloaded IFETCHratio is higher despite fasterwall. Therefore these data do not support dominant instruction-fetch starvation as the explanation for the fullkernel gap. They do not exclude occasional fetchlatency, establish exclusive eventcategories, or identify the remaining issuewait cause. No additive subtraction of differentpasses/wavepopulations.

Exactcommand, allcounters, resources and checks retained. No production/precision/power/kernel changes or modelTPSclaim.
