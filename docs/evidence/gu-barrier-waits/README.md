# GU full/preloaded barrier and issue-wait counters

Session1714 terminal0, lock released; existing eight-expert modes0/1, firstdispatch8/11, no build/newkernel. All independentBF16/checksum checks passed. Four requested SQevents fit onegroup.

|Counter|Full0|Preloaded1|Full/rawwave ratio|Preload/rawwave ratio|
|---|---:|---:|---:|---:|
|SQ_WAIT_BARRIER|115172499|59974742|7.428%|6.384%|
|SQ_WAIT_CNT_ANY|375634400|128830358|24.226%|13.713%|
|SQ_WAIT_INST_ANY|599920435|480858718|38.690%|51.183%|
|SQ_WAVE_CYCLES|1550570941|939493507|100%|100%|

SDK explicitly describes INST_ANY and WAVE_CYCLES in quadcycles(4cycles); BARRIER/CNT_ANY descriptions are blank for targetgfx1151 events42/36. Their rawsamewavebasis ratios above are not an independent unit calibration. Ratios are observed aggregate wave statistics, not exclusive wallfractions, not additive, and no50TFphysical-idle inference is warranted. INST_ANY increases as a ratio despite faster preloaded runtime; fewer useful operations/changed concurrency can expose issue waits.

Preloaded retains source stage barriers despite no ongoing writes. Measured barrier signal exists (~6.4% rawwavebasis), but this does not by itself prove those barriers cause a large walltime loss or authorize removing them. Any future diagnostic barrier-removal control needs its own correctness/resource qualification. Full/preloaded are different computations and times cannot be subtracted into exact phase costs.

Profiled durations2.5888ms(full)/1.5074ms(preloaded) retained only as instrumented context. No production/scheduling/precision changes. Commands/rawcounter/kerneltrace/logs included. No more jobs pending.
