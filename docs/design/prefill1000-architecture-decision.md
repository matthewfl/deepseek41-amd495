# Decision after exact hot-GU packet controls

Source/evidence assessment only. No build, GPU execution, new kernel, policy change or target revision. Goal remains1000 aggregate fresh prefill TPS for four128K streams at401408 capacity/four slots, unchanged precision/adaptive policy/power. Last authoritative full-context HTTP measurement is401.849TPS:524288tokens/1304.689s. Reaching1000 requires2.4885× end-to-end, or59.8151% less elapsed time. There is no newer qualifying HTTP result from these microcontrols.

## Scope and Amdahl decision

Authoritative retained **four16K**, synchronized2048/member profile: `ds41-benchmarks/prefill1600/cohort2048-two-pass-marker-profile-v2/{analysis.json,phase-analysis.json}`.173.028s wall;147.688s GPU interval union;25.340s outside that union. Those are NOT128K phase fractions. GPU unions identify families, not matrix-busy time; uncovered intervals are not all avoidable dispatch overhead.

|16K scope|Seconds|Wall fraction|Whole speedup if scope2×|If eliminated entirely|
|---|---:|---:|---:|---:|
|Compact GU kernels|30.989|17.91%|1.098×|1.218×|
|All routed GU/down/native kernels|61.016|35.26%|1.214×|1.545×|
|All dense GEMMs|35.903|20.75%|1.116×|1.262×|
|Entire packed-compute host phase|75.942|43.89%|1.281×|1.782×|

These are independent counterfactual bounds, not additive savings; packed phase contains routed FFN and shared/dense/other work. Even deleting the whole packed phase cannot supply2.4885× under this observed distribution. A hot48-only GU change has a smaller ceiling than all-GU elimination; route fraction65.7% is NOT measured time fraction. Latest exact BF16 packet/AoSoA/packet-lifetime controls show no material full-FFN improvement, so assign them zero serving credit. Retaining packed hot owners to amortize approximately9.46ms packing is bounded near4% of a230ms fixture FFN even before ownership/admission costs; it is not the next primary strategy.

The largest host phase is member preparation:92.048s host/72.694s GPU, versus75.942s packed host/72.591s GPU. Preparation includes30.175s dense GEMM,21.025s attention and8.592s conversion. Largest single GPU family is dense GEMM35.903s, not compact GU30.989s. Routing is still the largest coherent arithmetic family at61.016s. This demands a multi-family strategy, not interpreting all non-GU time as idle. Existing typed-BF16 materialization proposal removes under1.10× globally even with impossible total conversion/copy deletion; attention/dense overlap previously measured about1.005×; wider macrobands and persistent task queues have no demonstrated large incremental benefit. Do not revive those as proven solutions.

## Compute and occupancy evidence

Useful dot FLOPs count actual routed rows; issued WMMA dots round active expert rows to16-column fragments. The saved actual281-active roster has only4.79% issued-dot padding, while64/128-row decode/staging capacity can have larger waste. Thus descriptor capacity, useful FLOPs, issued FLOPs, codec VALU and scalar work are distinct. One layer8/position2048 all-format16 snapshot is not the full mixed-native16K run, nor the128K route distribution; its extracted baseline GGUF tensors are not authenticated exported live-version payloads.

Raw uniform register-only43–45TF/s is instruction-issue evidence, not a complete GEMM ceiling. Varying operands lowered raw throughput to about38TF/s under steady unchanged power; preloaded/GU controls retain routing/LDS/address/dependency work. Wide raw55KiB controls and failed higher-occupancy BM32 experiments rule out blaming allocation/residency alone. Calibrated unsaturated DDR in small controls does not prove whole-model compute saturation. Actual ATT observes CU1/SIMD0 waves, with unequal real/tail populations; it cannot establish GPU-wide idle.

The executed model arithmetic estimate at1000 is about18.416 useful TF/s, excluding codec/scalar overhead. Existing dense BF16 controls sustain roughly20–24TF/s on selected shapes; their input/output policy and useful-work scope must match before applying rates. They are neither a universal ceiling nor enough headroom to promise1000 across codec, attention, CPU and memory. A realistic architectural direction would improve operand delivery/precision-preserving GEMM execution across BOTH routed experts and dense/attention consumers, rather than introducing another weight representation. No such engine has yet demonstrated the required system gain.

## One experiment before choosing architecture

Profile the **actual next four-fresh128K workload**, same frozen runtime/config/power, with per-band early/middle/late attribution. Reuse `ds4.cohort.layer`, prepare/packed/finish markers and existing phase-analysis; record absolute position, actual member/effective rows, active causal-cone layers, membership, expert format/route histogram and all native/compact BIG/SMALL dispatch shapes. Include Engram-ready waits and complete HTTP timestamps, cached-token counters, cancellation/admission/fallback and swap/I/O receipts. Sample corresponding layer/role rosters if existing lease-held capture can do so without changing scheduling; export payload/version identity before calling a replay authenticated.

Analyze equal2048/member bands near position0,65536 and126976 separately, then integrate over the full run. Do not infer an8× attention multiplier or reuse16K fractions: compressor/history, cone pruning, native promotion and request membership can change. First decide whether late-band attention/dense or routed expert work dominates the actual remaining time. Only then build one bounded model-free replay of that dominant **complete operator/producer-consumer path**, using captured dimensions/rosters/operands and the existing baseline. A candidate must show material whole-phase gain including prep/owners, not merely a hot kernel. If routed work dominates, demand a complete original-precision expert execution-engine control; if attention/dense dominates, prioritize that measured operator family. This is a profiling decision gate, not an unqualified rewrite proposal.

Current source already serially prepares members, batches FFN and fences joins in `AdaptivePrefillCohortCoordinator::step` (`adaptive_prefill_stager.cpp:872–1020`); packed builder is `packed_prefill_ffn_graph.h`, original arithmetic is `mmb.cu`. No new scheduler, persistent owner, arena credit, macroband or overlap implementation should precede the128K distribution measurement. The gap is now representative full-system attribution, not another missing uniform raw peak.
