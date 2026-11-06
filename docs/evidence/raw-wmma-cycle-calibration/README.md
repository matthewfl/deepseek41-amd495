# Work-cycle calibration: stop before GU

One existing varying-operand raw WMMA pass, no build/kernel change. Process33812 normal0, lock released; **no canonical-GU pass followed**. The result closes this proposed utilization discriminator: `SQ_INST_CYCLES_VALU` is nearly an issued-instruction work statistic in this control, not matrix pipe busy time. It cannot distinguish mixed-instruction saturation from insufficient eligible waves.

## Known work and collection gate

Unchanged `raw-wmma-entropy-steady/raw-wmma-entropy`, pinned in plan.json, using [existing source](../../../bench/raw_wmma_entropy.cpp).80CTAs×256threads=640wave32 waves; each does512groups×4operand rounds×16independent accumulators=32,768native BF16 WMMA calls, **20,971,520/dispatch**,171.79869184GF. Four preloaded dyadic/random operand pairs rotate; this is not a realistic full changing-K stream or universal GEMM ceiling.55,296B dynamic LDS is retained; it is reported in the JSON dispatch even though generic CSV LDS_Block_Size is0.

Only500th `operand_ring<16>` was counter-collected. Finalized kernel trace confirms ordinal500/dispatch503; first entropy1 warmup reports592timed repeats plus its initial launch, proving selection remains in that varying-operand phase. All9 original full numerical checks pass under their unchanged thresholds (random recurrence is not CPU-bit-exact; NMSE3.814e-18/maxabs3.052e-5). No GDB inside the profiler.

Exactly **one `--pmc`**,4SQevents plus separate GRBM, no replay/multipass option. SDK creation succeeded; JSON contains one dispatch-counter callback with81instance records, all5requested metrics at the same dispatch/timestamps. No silent multiplexing or counter replay was used. CSV provides sums; JSON retains separate raw values and dimension metadata, as documented by [AMD's matching SDK7.14 guide](https://rocm.docs.amd.com/projects/rocprofiler-sdk/en/docs-7.14.0/how-to/using-rocprofv3.html).

## Actual values

| Metric | Aggregate | Per known WMMA |
|---|---:|---:|
|SQ_WAVES|640|—|
|SQ_INSTS_VALU|21,800,960|1.039551|
|SQ_INST_CYCLES_VALU|21,885,440|1.043579|
|SQ_CYCLES|182,939,940|—|
|GRBM_GUI_ACTIVE|9,146,997|—|

Work cycles / VALU instructions =1.003875. There are1,296other counted VALU instructions/wave and1,428work-event units/wave above known WMMA. This event therefore does **not** charge each WMMA its full multicycle execution latency. It remains an overlapping execution-work metric, not a wall-time partition. Its raw aggregate work/SQclock ratio0.119632 is **not11.96% arithmetic utilization**.

JSON advertises20SQinstances:5WGP×2shader arrays×2shader engines, INSTANCE size1, with **no SIMD dimension**. Every SQ_CYCLES record equals9,146,997, exactly the single GUI value; thus the aggregate denominator is20×GUI, not an independently proven80-SIMD clock capacity (agent metadata advertises80SIMDs/40CUs). Preserve this observed topology instead of applying an arbitrary×4 or the description's per-SIMD label literally. Callback records contain only counter_id, not instance_id; per-instance arrays and metadata are retained, but their positional WGP join is not asserted. All20values happen to be equal within each metric here.

Instrumented selected duration5.172640ms (~33.213TF/s) is separate from the original unprofiled~38.057TF/s measurement. Read-only asynchronous power/core-clock samples are retained separately; they are not interventions or a causal power/clock explanation.

## Why stop

Earlier [full/preloaded GU counters](../gu-lds-latency/README.md) already gave work/VALU ratios1.0354/1.0593. This calibration resolves the missing matrix weighting: near-one work units per known WMMA does not calibrate scalar+matrix shared-issue capacity. Neither these events nor SQ_WAVES expose ready/eligible waves. A new GU collection would add another work-density ratio without resolving the requested cause, so it was deliberately not run. Do not subtract raw ratios from1 or infer hidden-wave wait as device idle.

For any later canonical-uniform work audit, the correct Native48 compact count is336experts×18Mtiles=6,048realCTAs,48,384realwaves×5,120WMMA=247,726,080WMMA. Descriptor capacity769 launches18×769=13,842CTAs/110,736waves;48native-format-filter and385sentinel descriptor rows account for62,352nonmath waves. Do not compare SQ_WAVES to only real waves. These counts are conditional on the verified uniform128routes/expert and BM128/BN128/WTM32/WTN64 symbol, not arbitrary hot rosters.

Reproduce preparation/analysis with prepare_raw_wmma_cycle_calibration.py and analyze_raw_wmma_cycle_calibration.py. run_raw_wmma_cycle_calibration.py executes only the already-authorized single raw pass under the external flock. Raw paths/hashes, plan, complete log, per-instance records and counter CSV are retained. No production edits or new kernel/shape/decode experiment.
