# Current prefill profile and the remaining1600TPS gap

The completed unprofiled four-by131072 baseline is**401.849TPS**, taking1304.689seconds for524288 fresh tokens. The requested1600TPS requires327.68seconds: a further**3.982×** gain. Full401408/four-slot capacity, six routed experts, current numerical policy and chassis mode remain unchanged. [Serving evidence](evidence/four-stream-two-pass2048-128k/README.md).

The latest actual four-by16K diagnostic uses the same2048-row path plus optional cohort ROCTX scopes and SDK tracing. It completed in173.028seconds (378.759TPS), with147.688seconds of GPU interval occupancy and25.340seconds uncovered. This instrumented rate is not a replacement for the128K baseline. The fresh clock translation is0ns with70ns bracket uncertainty. Exclusive host phase intervals and assigned-plus-unassigned GPU intervals close exactly. [Profile receipts](evidence/four-stream-prefill/cohort2048-marker-profile-v2/README.md).

| Disjoint kernel-family grouping | Observed seconds | Illustrative40.96s budget | Required reduction |
|---|---:|---:|---:|
| Compact and native routed FFN kernels |61.016|15.000|4.07×|
| Dense GEMMs |35.903|9.000|3.99×|
| Attention, including new two-pass stages |21.043|5.000|4.21×|
| Other GPU kernels, including conversion and FFN preparation |29.726|7.000|4.25×|
| Wall outside GPU interval union |25.340|4.960|5.11×|
| Total |173.028|40.960|4.22×|

The budget is an illustration of how broad the required change is, NOT a claim these times are achievable or that every component must improve by these exact factors.40.96seconds is65536/1600 for this shorter workload. Some host gaps are profiler/marker perturbation;128K indexer/history costs differ, and the family-union sum exceeds the total GPU union by only16.3microseconds in this trace, below the table precision. General overlapping traces require full interval-union accounting. Removing the entire measured routed FFN family would still leave112seconds: FFN alone cannot produce the requested rate.

The coarse preparation envelope is92.048seconds with72.694seconds GPU occupancy; packed compute75.942/72.591seconds, and finish3.240/2.231seconds. Packed graph build0.0059seconds, allocation0.0737seconds and retirement0.0178seconds are too small to prioritize. No Engram-not-ready polls were observed. Host-envelope-minus-GPU time is not automatically removable CPU work or diskIO; it includes existing synchronization and instrumentation.

The2048 two-pass attention operator is locally1.354× faster than its fused reference and already integrated. Its complete scratch increases74.4MB. Broader quality equivalence remains distinct from local attention checks; both stager versions retain the same known serial-versus-packed numerical failures. The exact expanded-BF16 expert control was26–29% slower even excluding expansion. Two installedCK WMMA pipelines passed numerical checks but were slower than rocBLAS on both large projection shapes. Larger logical FFN batches have no demonstrated large incremental benefit over current packing. These paths are not being enabled or retuned blindly.

Next bounded investigations are: an exact compact-weight layout/pipeline control targeting codec/data movement without expansion; a matched cross-stream dense-projection batching control with complete retained-owner memory proof; and a discriminator for actual preparation/dispatch cost versus profiler overhead. Source review precedes implementation, and GPU controls remain serialized. A passing small control is not target completion: the final gate remains four fresh128K HTTP prompts at at least1600aggregateTPS, followed by the requested notification.

## Follow-up exact controls

The same-size K-major IQ2 layout preserved encoded bytes, decoded values and full GU output, but improved the selected stage only2–3%; no production integration. The production-format fixed prepare graph then obtained a complete161,300,480-byte scratch proof and performed one actual capture/two warm replays, matching416,376,888bytes of restored tensor state. Warm eager33.523ms versus replay33.387/32.969ms provides only about1% sampled improvement, not a robust serving speedup. The outer fixture subsequently exceeded its unchanged256MiB pool on a different398,565,376-byte request, so complete lifecycle qualification failed. Neither result justifies a large serving rewrite. [Replay evidence](evidence/four-stream-prefill/fixed-prepare-replay-control/README.md), [layout evidence](evidence/iq2-soa-gu-control/README.md).

Current exact bounded investigations have not established a credible route to the remaining3.982× full-context improvement. That is not a proof of hardware impossibility. The user has confirmed that activation precision must remain unchanged; lower-precision activation experiments are excluded. No such precision change has been made. No completion notification has been sent.

## Same-precision roofline interpretation

The completed single-stream128K measurement is331.042TPS/395.938seconds, zero cached tokens. It predates the latest2048/two-pass changes and used1024-row bands; therefore331 versus401.849 aggregate is not a same-build scaling A/B. A latest-build single-stream128K result has not been collected.

The exact executed schedule requires approximately18.416GF of useful dots per prompt token. The current four-stream result corresponds to7.40 useful TF/s. Sustained representative BF16 library GEMMs measured19.5–24.4TF/s; the matched register-only WMMA operand-ring control measured about43.5TF/s. All retain the existing power policy. The raw control omits loads, decoding, routing and other model work.

| Conditional arithmetic reference | Aggregate prompt TPS |
|---|---:|
| All useful dots at19.5TF/s, no other work |1059|
| All useful dots at24.4TF/s, no other work |1325|
| All useful dots at43.5TF/s, no other work |2362|
|19.5–24.4TF/s dot rate with20–35% time for other work |688–1060|

These are arithmetic scenarios, not measured serving rates or hard physical bounds. The last row is a rough700–1000TPS planning envelope requiring substantial improvements, not an established achievable maximum.1600TPS requires29.47 useful TF/s averaged over the entire run; reserving20% of time for non-dot work raises the required dot-kernel rate to36.83TF/s, and30% raises it to42.09TF/s. That is much closer to the register-only result than existing full GEMMs, while actual model operators also incur irregular access, codec and scalar costs.1600 is not currently justified as an engineering forecast at unchanged precision/power, although these results do not prove it physically impossible.

This is a compute-side roofline/work budget, not a complete measured memory roofline. A defensible exact maximum still requires actual per-component DRAM traffic/cache reuse and matched sustained bandwidth at these shapes; nominal model bytes cannot substitute for those measurements. Attention/KV histories are independent across streams. Existing large dense GEMMs already show flat or small throughput gains when widened2048→8192, so four streams cannot be assumed to multiply single-stream prefill throughput by four. [Arithmetic schedule](prefill-dot-budget.md), [sustained GEMMs](evidence/bf16-compute-roofline-2026-11-04/README.md), [raw WMMA](evidence/raw-wmma-operand-ring/README.md).

The 700–1000 planning scenario must not be treated as an architectural ceiling: both the current library rate and the assumed non-dot fraction can change with a redesigned pipeline. The follow-up [MoE architecture analysis](moe-prefill-architecture-gap.md) gives actual matrix shapes, expert arithmetic intensity, new bounded wave-wait counter measurements, and a persistent ready-task pipeline proposal. It identifies substantial instruction/dependency overhead without incorrectly attributing all waits to DDR or forecasting a speedup from overlapping counters. No production implementation or new full-model result accompanies that analysis.
