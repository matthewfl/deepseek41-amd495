# GU full versus preloaded LDS dependency counters

One bounded three-pass counter experiment, session28469 exit0; all checksum/independent-BF16 checks passed, lock released. Existing eight-expert ablation unchanged, modes0(full) and1(preloaded) first occurrences only, dispatch8/11. No compile, tuning or production change. Full/preloaded runtimes are different computations and cannot be subtracted into exact stage times.

|Counter|Full0|Preloaded1|
|---|---:|---:|
|SQ_INSTS_LDS|7059456|5967360|
|SQC_LDS_IDX_ACTIVE|28237824|23869440|
|SQC_LDS_BANK_CONFLICT|73728|73728|
|LdsLatency cycles|60.889026|82.116370|
|SQ_WAIT_INST_LDS quadcycles|1961734|7778946|
|SQ_WAVE_CYCLES quadcycles|1577851602|949844888|
|SQ_INST_CYCLES_VALU SIMDcycles|82797696|10717056|
|SQ_INSTS_VALU|79967232|10116864|

SDK defines `LdsLatency=reduce(accumulate(SQ_INST_LEVEL_LDS,HIGH_RES),sum)/reduce(SQ_INSTS_LDS,sum)`, unitcycles. SQ_WAIT_INST_LDS and SQ_WAVE_CYCLES both use4cycle units; raw ratio0.1243% versus0.8190% is a wave-cycle issue-wait ratio, NOT wall time or physical LDS pipe utilization. Per-SIMD/per-SE aggregation and nondeterministic counters limit interpretation. Indexedactive is exactly4×LDSinstructions for BOTH: documented emulatedC1 relationship, not an independent physical-busy observation. Conflict/indexedactive0.2611%/0.3089%; no large bank-conflict signal, not proof of an ideal bandwidth ceiling.

Preloaded finishes faster while derived average LDS latency increases. Removing global/decode work can expose LDS dependencies and change concurrency; this does not establish LDS waits as the dominant full-kernel wall bottleneck. No50TFphysical-idle inference or VALU-derivedWMMApeak is made. Multi-pass durations vary and are retained raw.

Actual fixture hipFuncGetAttributes reports full253VGPR,preloaded184VGPR, both55296B LDS,localbytes0, occupancyAPI oneactiveblock/CU. SDK genericVGPR field differs forpreloaded; do not replace the actual attribute receipt with it. No occupancy interpretation beyond the observed API output.

`run.sh` contains exact requested threegroups: VALUissue/LDSwait/wavecycles; indexedactive/conflict/LDSinst/GRBM; derivedLdsLatency+LDSinst. Outer command used exclusiveGPUflock120stimeout and existingSDK7.14/provider+fixture libraries. Counter definitions from SDK config.yaml; raw values, allkerneltrace resources and checks retained. No further tests pending.
