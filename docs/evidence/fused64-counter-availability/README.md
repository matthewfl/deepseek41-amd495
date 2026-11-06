# gfx1151 whole-device issue-counter availability and limits

Offline source audit only. No GPU/tool initialization, build, new counter pass or kernel variant. `definitions.json` extracts the installed SDK7.14 target definitions, descriptions, exact expressions, event IDs and config hash; `extract.py` reproduces it. Existing successful provider/counter receipts establish the collection path, but newly listed groups still require runtime availability/slot checks.

## Available versus unavailable

|Signal|Advertised gfx1151 metric|Meaning/limit|
|---|---|---|
|Instruction mix|SQ_INSTS_VALU/SALU/LDS/ALL|Issued wave instruction counts, aggregate per SE; not cycles or lane FLOPs|
|Dual VALU|SQ_INSTS_DUAL_VALU_WAVE32|VOPD instruction count; must not count one dual instruction as one scalar arithmetic op|
|VALU work cycles|SQ_INST_CYCLES_VALU, event103|SIMD execution-work cycles; overlapping V_OP32_1/T counted separately, **not a busy-time percentage**|
|Clock denominator|SQ_CYCLES, event2|Clock cycles, reported per SIMD; preserve dimensions/aggregation before normalizing|
|Wave residence|SQ_WAVE_CYCLES, event24|Aggregate wave-cycles in **quad-cycles (4 cycles)**; nondeterministic, not eligible waves|
|SE presence|SQ_BUSY_CYCLES, event3|SE clock cycles with any active wave; not number of active CUs/waves or arithmetic busy|
|Wave arrival|SQ_WAVES, event4|New waves; count/shape integrity check, not occupancy|
|Wave waiting|SQ_WAIT_ANY/INST_ANY|Quad wave-cycles; overlapping wave-based wait, not device idle|
|More waiting|SQ_WAIT_CNT_ANY/BARRIER/IFETCH|Target events36/42/41 exist but SDK descriptions are blank; official ComputeProfiler ratios use wave-cycle denominator, not elapsed wall|
|LDS instruction waiting|SQ_WAIT_INST_LDS|Quad wave-cycles waiting to issue LDS, not all LDS load latency|
|LDS request behavior|SQC_LDS_BANK_CONFLICT/IDX_ACTIVE|Target-supported ratio of request events; not occupied matrix/issue cycles|
|**Unavailable dedicated matrix signal**|No gfx1151 SQ_INSTS_WMMA/WMMA_ACTIVE/WMMA_CYCLES|Do not import MFMA/CDNA or gfx1250 WMMA metrics|
|**Unavailable readiness signal**|No eligible/ready-wave or issue-slot-active metric found|Resident waves plus waits cannot uniquely tell no-ready-wave time from shared-issue saturation|

`VALUUtilization` is a divergence/thread-activity metric on gfx9, not gfx1151. SDK `VALUBusy` is defined for gfx9/gfx12, not1151; `SALUBusy`/SQ_INST_CYCLES_SALU are gfx9-only here. Their familiar names are not permission to apply those formulas to RDNA3.5. No defensible current hardware percentage of WMMA pipe utilization or eligible SIMD issue occupancy is exposed by these definitions.

## Exact formulas and what can be concluded

For the matched production2048/full640 case, the validated source and ATT give32768wave32 waves (2048CTAs×16waves),640WMMA/wave =**20,971,520 matrix instructions**,171.79869184GF of dot work. This is a count for that full-valid fixture, not all clipped serving bands. Raw counter calibration `~/.cache/ds41-runs/raw-wmma-counter-calibration/calibration_counter_collection.csv` has640waves×32768knownWMMA =20,971,520, and SQ_INSTS_VALU=21,013,120 (65extra/wave), confirming **WMMA is included once in the aggregate VALU count** in this wave32 control. It is not a separate matrix-instruction counter.

Consequently `SQ_INSTS_VALU - known_WMMA` gives an aggregate other-VALU count for the deterministic full640 fixture, with VOPD/skip conventions retained. Divide by knownWMMA for a work-mix statistic; do not multiply aggregate VALU by wave_size and call it matrix FLOPs. ATT's14.225 otherVALU decoded entries/WMMA count dual encodings once and are sampled; global PMCs may have different dual-instruction accounting. Prior FFN12.59otherVALU/WMMA,0.24%bank-conflict and~0.3%LDS-issue-wait receipts are different kernels, not current attention evidence.

Useful safe ratios within a matching pass are `4*SQ_WAVE_CYCLES/SQ_WAVES` (mean wave lifetime in cycles, conditional on documented quad units), `SQ_WAIT_INST_ANY/SQ_WAVE_CYCLES` and `SQ_WAIT_ANY/SQ_WAVE_CYCLES` (raw wave-wait ratios when both quad-wave units agree). Blank-description wait subclasses should remain explicitly labeled source-formula wave ratios, not independently calibrated physical units. They overlap and do not form a partition. None is the percentage of wall during which no wave could issue.

SDK advertises `MeanOccupancyPerCU = sum(SQ_WAVE_CYCLES)/max(GRBM_GUI_ACTIVE)/CU_NUM`, `MeanOccupancyPerActiveCU = sum(SQ_WAVE_CYCLES)/sum(SQ_BUSY_CYCLES)`, and `OccupancyPercent =100*sum(SQ_WAVE_CYCLES)/max(GRBM_GUI_ACTIVE)/CU_NUM/32`. Preserve these verbatim as **SDK-derived metrics**, not a newly verified CU/WGP/SIMD normalization. The raw descriptions mix quad-wave cycles, per-SE busy clocks and CU naming; arbitrary extra×4 or CDNA's4SIMDs/CU is not justified. Validate topology, returned instance dimensions and a known-residency calibration before calling a number actual occupancy percentage. Active resident waves are still not eligible waves.

Likewise `sum(SQ_INST_CYCLES_VALU)/sum(SQ_CYCLES)` is at most execution-work per reported SIMD-clock statistic after dimension checks; overlap counting can exceed one and inclusion/weighting of WMMA is not specified by the description. A known-WMMA control could calibrate its contribution. It cannot currently be renamed mixed-issue busy or subtracted from1 to infer starvation. `SQ_BUSY_CYCLES` near GUI duration only proves some SE wave presence, even if most CUs are empty.

## Minimal measurement plan, not authorization to run

Use the **same current production2048 actualGGML fixture and frozen DSOs** as `current-production-fused64-att`, first exact consumer dispatch, all numerical oracles retained; collect at most four SQ event counters per pass plus GRBM. Existing SDK/provider setup and serialized flock apply. First verify counter planning supports each group; do not silently multiplex arbitrary populations.

1. Mix: SQ_WAVES, SQ_INSTS_VALU, SQ_INSTS_SALU, SQ_INSTS_LDS; GRBM_GUI_ACTIVE.
2. Residence/work: SQ_CYCLES, SQ_WAVE_CYCLES, SQ_BUSY_CYCLES, SQ_INST_CYCLES_VALU; GRBM_GUI_ACTIVE.
3. Issue/dependencies: SQ_WAVE_CYCLES, SQ_WAIT_INST_ANY, SQ_WAIT_CNT_ANY, SQ_WAIT_BARRIER; GRBM_GUI_ACTIVE.
4. Fetch/LDS (only if needed): SQ_WAVE_CYCLES, SQ_WAIT_ANY, SQ_WAIT_IFETCH, SQ_WAIT_INST_LDS; GRBM_GUI_ACTIVE. Bank-conflict pair can be a separate already-qualified SQC group.

Record all per-instance values and same-pass dispatch duration/grid/resources, not only a reduced CSV percentage. Check32768waves/full640 matrix count, exact loaded code identity and deterministic inputs. Compare group dimensions before combining ratios. Different counter-pass wall times must not be added as components. A later matched random-operand pure-WMMA control can calibrate work-cycle response, but register-only38–45TF/s is not an established achievable ceiling for this188VGPR/LDS/softmax algorithm or all data power states.

This plan can distinguish large issued nonmatrix work, low wave residence, wave instruction-issue waits or SE launch gaps. It **cannot cleanly distinguish saturated mixed instruction issue from insufficient eligible waves on its own**. A causal timing/control plus these counters and specific ATT dependencies is still needed; high wait/low bank-conflict alone does not choose a kernel rewrite. The successful ID-drain removal with no reliable whole-op improvement is exactly why a sampled wave wait cannot be declared the server critical path.

Primary local sources: installed SDK `share/rocprofiler-sdk/config.yaml`; clean official rocm-systems commit7da43026e4f2ef7600433c38c820732f7a205d22, `projects/rocprofiler-compute/src/rocprof_compute_soc/analysis_configs/gfx115x/{0200_system_speed_of_light,0400_roofline,0700_workgroup_processor}.yaml`. Its gfx115x roofline explicitly lacks a dedicated WMMA row. No package installation or hardware access was performed.
