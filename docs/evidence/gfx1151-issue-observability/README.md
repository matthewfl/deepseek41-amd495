# gfx1151 whole-WGP issue observability: source gate

No build/GPU/counter collection. Installed provider: SDK7.14 `~/.cache/ds41-sdk-attach-7.14/share/rocprofiler-sdk/{basic_counters.xml,config.yaml}`. Cached primary source: ROCm/rocm-systems commit7da43026e4f2ef7600433c38c820732f7a205d22. Exact hashes are retained. Local provider descriptions are not silently upgraded to documented hardware semantics; cached register enum names establish selectors, not event counting rules.

## What is available

|Actual provider name / gfx11 selector|Meaning and limitation|
|---|---|
|SQ_CYCLES /2|Clock counter, not issue opportunities. Prior calibration returned20 SQ-instance records equal to GUI cycles, without a SIMD dimension; do not multiply into80-SIMD capacity.|
|SQ_BUSY_CYCLES /3|Installed config describes clock cycles with any resident wave in a shader engine, explicitly not number of active waves. Residency can include all waves waiting. Not execution/issue busy. Old primary basic XML merely says SQ reports busy; that weaker description does not justify a new utilization formula.|
|SQ_WAVES /4|Dispatched wave count. Includes sentinel/wrongformat launch waves; not ready/eligible waves.|
|SQ_WAVE_CYCLES /24|Primary gfx11 basic XML: increments by number of living valid waves each cycle. Installed config carries inherited quad-cycle language elsewhere: preserve the unit ambiguity and prior calibration, not CDNA normalization. It is wave lifetime sum, not global time union.|
|SQ_WAIT_INST_ANY /26; SQ_WAIT_ANY /35|Issue-wait / any-wait wave statistics. Provider XML versus YAML differs cycles/quad-cycles wording. They do not supply the joint event that **all** resident waves lack a ready instruction.|
|SQ_WAIT_INST_LDS /29; SQ_WAIT_CNT_ANY /36; SQ_WAIT_IFETCH /41; SQ_WAIT_BARRIER /42|Target events exist.36/41/42 have blank installed descriptions. Subclass wave-wait counts, not whole-WGP idle; not additive/exclusive wall fractions.|
|SQ_INSTS_ALL /48; SQ_INSTS_VALU /62; SQ_INSTS_SALU /58; SQ_INSTS_SMEM /59; SQ_INSTS_FLAT /56; SQ_INSTS_LDS /57|Issued work counts. Useful for a census or instructions/second, but not issue-capacity/eligible-wave utilization without a calibrated arbitration model.|
|SQ_INST_CYCLES_VALU /103; SQ_INST_CYCLES_VMEM /106; SQ_INST_CYCLES_LDS /109|Execution-work / operand-send accounting. The existing raw-WMMA calibration already rejects treating103 as matrix-busy cycles. SQC_LDS_IDX_ACTIVE261 also empirically tracked LDS instruction count in prior controls. Do not repeat those collections as a new busy metric.|

The explicitly named `SQ_INST_CYCLES_VALU_WMMA` in config.yaml:6442 is **gfx1250 only**, not gfx1151. gfx115x Compute0700 leaves WGP Utilization avg/min/max literally `None` even though its prose describes a desired utilization concept. Its wait metrics divide aggregate wave waits by wave life; none implements the missing scheduler-ready predicate. No supported CDNA ScaPipe/ValuPipe/MFMA formula can be imported to fix this.

## New lead, but not a legitimate measurement yet

Cached official `projects/aqlprofile/linux/soc21_enum.h:15586–15609` names `SQ_PERF_SEL_WAVE_READY=0x19` (25), plus WAIT_INST_VALU27,WAIT_INST_SCA28,WAIT_INST_VMEM32,WAIT_DEPCTR46. The installed provider has **no SQ_WAVE_READY definition**, and the reviewed primary enum has no semantic description. It does not establish whether25 counts ready wave-cycles, cycles with any ready wave, a sampled/level signal needing ACCUM_PREV, which SIMD/WGP/SE domain it covers, or what makes an instruction ready. Likewise INST_CYCLES_VALU_NO_COEXEC105 is an enum name, not a documented idle metric.

Thus do not add a metric alias and blindly collect event25 as global readiness. If AMD's matching SPG performance specification or equivalent primary description becomes available, this is the most relevant missing semantic lead. Required information: exact increment predicate, wave vs Boolean-time basis, per-instance/SIMD selection, perf-enable window, counter slots/accumulator requirements, and clock domain. A count of *ready waves* would still not directly measure cycles with **zero** ready waves; a Boolean any-ready counter on the same WGP clock basis could, if explicitly specified/calibrated. Aggregate marginal wave counts cannot reconstruct simultaneous readiness across four SIMDs.

## Decision / smallest legitimate next step

There is no newly validated installed metric set that separates whole-WGP instruction issue saturation from all-wave delivery waits. Do not repeat the raw-WMMA work-cycle ratio, combine four separate SIMD ATT dispatches into a global-idle timeline, or infer utilization from summed per-wave stalls. Existing ATT coverage establishes sampled-wave dependencies only.

The next step is **semantic documentation**, not another counter pass. Only after event25's predicate is established would a bounded calibration be justified: compare an ISA-verified independent-instruction loop and a dependent-load/wait loop with matched geometry/residency and known dynamic work, retaining raw per-instance clocks/readiness records in one pass. An independent branch/empty control checks lifetime/window leakage. Change wave multiplicity once only if the definition leaves wave-count-versus-any-ready ambiguity. Reject the metric if it behaves as a work count, requires undocumented scaling, or lacks a same-domain denominator. Such controls could validate a documented event; empirical differences alone would not prove undocumented whole-device idle semantics. No calibration kernel or collection is prepared/authorized by this source gate.

Relevant prior evidence: [raw-WMMA cycle calibration](../raw-wmma-cycle-calibration/README.md) (20-instance topology and work-count result), [GU barrier/wait counters](../gu-barrier-waits/README.md), and Compute gfx115x0700's unimplemented utilization field. These close a tempting but invalid utilization inference; they do not prove that canonical GU is issue-saturated or optimal.
