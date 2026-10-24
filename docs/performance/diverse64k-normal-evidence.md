# Fixed four-sequence 64K normal qualification

The clarified goal remains unmet. All four preselected contexts completed, but pooled sustained decode is **16.839519 TPS** (1020 post-prefill outputs / 60.5718 native decode seconds), below 17 by 0.9530% throughput. Arithmetic mean is 16.898701 TPS and is not the acceptance metric. Prefill pooled **506.069693 TPS**, with minimum individual **502.080767 TPS**, passes 500. Functionality passed, headline eligible, GDB0; no profile promotion or completion notification.

| Sequence | Prefill TPS | Decode TPS | Outputs/round | Mean round ms | Accepted/proposed |
|---|---:|---:|---:|---:|---:|
| cold64k | 510.970474 | 16.821690 | 1.9922 | 118.456 | 127/184 |
| suite-code64k | 503.641131 | 18.596985 | 2.3832 | 128.177 | 148/194 |
| suite-science64k | 507.681927 | 16.143736 | 1.8750 | 116.169 | 119/193 |
| suite-practical64k | 502.080767 | 16.032392 | 1.8889 | 117.840 | 120/196 |

Each selected case has exactly 65536 actual prompt tokens, 65536 freshly prefilled tokens, zero cached-prefix tokens and 256 completed outputs (255 post-prefill). No slow, incomplete or EOS case was excluded. Fixed corpus/task/order was persisted before launch. The separate KV-reusing follow-up is excluded from both suite aggregates. Both decode measurements and prefill scopes are explicit; lower round latency can be offset by lower committed output yield.

All six native summaries match exactly one HTTP case by CLOCK_MONOTONIC containment. Width/cost/replay rows join that native identity; no request-number or executor-slot ordering assumption is used. Width cost values are terminal learned EMAs, not matched independent per-width benchmark estimates. All details are preserved in JSON.

Source ca190f5 harness used unchanged 7ab2655-built native payloads; all four current binary/library hashes match recorded values. Strict ratio1/exact indexer/native target and B2 paired qcap3 remain enabled, source weights unchanged. No SDK/perf/capture instrumentation. Actual 169 static norm mirrors, q2/q3 target batch graph announcements and 1024-thread paged journal logs are present. These graph-build announcements are not per-invocation counters.

Timed normal publication 66 and process swap 0, final native VmSwap 0. Baseline residency remains complete; physical snapshot bytes are not global high-water bounds. Startup/final read-only policy remains OS balanced/powersave/balance_performance; chassis unknown and untouched. Replay resources and reason-specific counters are retained in JSON. Different passage acceptance and adaptive expert rosters constrain attribution; this result cannot be combined with isolated earlier passing profiles.
