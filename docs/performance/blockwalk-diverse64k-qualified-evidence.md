# Qualified fixed four-sequence 64K profile

Independent audit **PASS** under the clarified acceptance rule: pooled sustained decode **17.024515302 TPS** = 1020 post-prefill outputs / 59.9136 native decode seconds. Every full 64K prefill exceeds 500 TPS: minimum **503.014896413**, pooled **506.338307016**. Arithmetic mean decode 17.104603417 is separate and is not the gate. Margin above 17 is only 0.1442%; this is one fixed workload suite, not a universal throughput guarantee.

| Sequence | Prefill TPS | Sustained decode TPS | Outputs/round | Mean round ms | Accepted/proposed |
|---|---:|---:|---:|---:|---:|
| cold64k | 514.904787 | 16.678767 | 1.9466 | 116.734 | 124/189 |
| suite-code64k | 503.014896 | 19.174807 | 2.4519 | 127.907 | 151/197 |
| suite-science64k | 504.498346 | 16.101331 | 1.8889 | 117.332 | 120/199 |
| suite-practical64k | 503.126886 | 16.463509 | 1.9318 | 117.365 | 123/193 |

All four preselected corpus/task/order cases completed exactly 65536 actual and freshly prefilled tokens, zero cached-prefix tokens and 256 outputs each. Decode excludes the first prefill-supplied token. No incomplete/EOS/slow case was dropped. The additional KV-reusing follow-up is excluded from the pooled result. All six native summaries join uniquely by CLOCK_MONOTONIC containment and generated counts; IDs are not used to infer phase. Width-specific terminal cost estimates remain learned EMAs, not independent per-width benchmarks.

Run decode17-b2-blockwalk-diverse64k-v1, source b10fc57, completed functionality and GDB0 with headline eligibility. No SDK/perf/capture instrumentation. Current four executable/library hashes match recorded payloads before any subsequent build. Strict ratio1 target verification, exact indexer, unchanged native target weights/codecs and proposal-only native B2 paired qcap3 remain. Actual effective B2/qcap3 forwards 3/131/30/104/135/132, 169 exact static norm mirrors, q2/q3 batched target graph construction and 1024-thread prefix journal logs are preserved. Small integrated correctness/rollback fixtures establish exact map and scan arithmetic; this run does not turn approximate vocabulary shortlisting into a universal recall guarantee.

Actual replay 22 captures/488 replays/50 warmups/zero fallbacks. Peak 6 live executables, 21302 aggregate HIP nodes, largest 4529 and 2788865 signature bytes remain below 6/32768/8192/8MiB limits. Dedicated replay 256MiB and ordinary 1GiB startup quotas are unchanged; metadata 16MiB ceiling remains maintained-test qualified, not inferred from signature bytes. Normal timed publication 81, 65 hot versions, 1222041600 optional physical snapshot bytes, load_failures 0. Snapshot bytes do not prove a global high-water. All 7680 baseline groups resident with no demand wait/reclaim/reload. Timed/ready/final process swap 0, final native VmSwap 0; reserve-only moderate pressure, severe=false, no guard bypass.

Actual during-live and final read-only observations show OS balanced, governor powersave and EPP balance_performance; chassis mode unknown and untouched. Observations are timestamped, not retroactive prelaunch proof. Different passage acceptance, width mixes and expert rosters prevent attributing pooled improvement solely to block walking. Independent audit does not itself promote defaults; parent must review exact manual preset parity before delivery.

After that audit, the parent promoted the manual strict-MTP/two-slot preset.
All 92 policy settings independently match this run's actual environment. A
final check also matches the three prepared model/state paths: all 95 recorded
environment values and all four current native payload hashes match. The 24
configuration tests and schema-only `scripts/serve.sh --check` pass. Native
payloads are unchanged by the launcher promotion. Start manually with
`scripts/serve.sh`; no service or autostart is installed. Pending HC and MTP
replay prototypes were not merged into this qualified build.
See the [delivery audit](blockwalk-delivery-audit.json).
