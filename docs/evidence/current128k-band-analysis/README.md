# Whole-run and absolute-band attribution: offline analyzer ready

`bench/analyze_prefill_bands.py` is source-only preparation during the actual128K run. No live trace, historical large trace, model or GPU was processed. A tiny synthetic CPU test passes nested phases/gaps, overlapping GPU families, boundary-split kernels, different actual layer counts, missing requested bands and full CSV/SQLite interval closure. A copy is ready beside the active run's existing analyzer as `analyze_bands.py`; this does not change the frozen runtime or workload.

After launcher and controller are BOTH terminal0:

```sh
python /home/llm-server/ds41-benchmarks/prefill1000/four128k-current-marker-profile-v1/analyze_bands.py \
 /home/llm-server/ds41-benchmarks/prefill1000/four128k-current-marker-profile-v1 \
 --output /home/llm-server/ds41-benchmarks/prefill1000/four128k-current-marker-profile-v1/band-analysis.json
```

Default refuses missing/nonzero terminal receipts. It clips marker/kernel timestamps to actual HTTP request→prefill completion window using fresh BOOTTIME/MONOTONIC calibration. Absolute bands are read from `work_id`; actual layer/phase/member/token metadata are counted, never assumed40layers/four members/8192effective FFNrows. Whole-run and requested0/65536/126976/129024 summaries share one analysis, with missing bands explicit. All observed bands and per-layer GPU unions are retained for reconstructing chronology rather than selecting only favorable examples. Current roster dump is OFF; no expert histogram or selected-payload identity is invented.

Host attribution uses disjoint temporal partitions: actual layer ranges, nested prepare/build/allocate/compute/finish/retire ranges, Engram-not-ready ranges, gaps within an observed band envelope, and globally unassigned time. Kernel intervals are split at these boundaries; boundary-split kernel count and same-rank overlap diagnostics are reported. Attribution is clock intersection, not an inferred launch dependency. All GPU rows/pieces spill to temporary SQLite on disk, then ordered union accumulation avoids storing millions of Python kernel records. Temporary DB is removed on completion/failure.

Three closure identities must be exactly zero: exclusive host phases minus HTTP wall; disjoint phase GPU unions minus whole GPU union; disjoint band GPU unions (including unassigned band) minus whole GPU union. Unassigned GPU/time is visible. Family GPU unions may overlap, so their excess is reported rather than forced to zero or summed as an exclusive critical path. Family labels are kernel-name associations; unclassified kernels remain explicit. Native/compact names and general dense families do not establish per-role matrix shapes or useful/issued FLOPs. Marker `tokens` describes the surrounding member profile, not necessarily the cone-clipped packed rows.

Outputs include whole-run GPU interval presence/uncovered wall, family totals, phase closure, actual band/layer/member counts and per-band family/phase unions. These are not hardware busy, global SIMD idle, or causal speedups. The128K profile must be compared with its own measured HTTP interval; old16K fractions and historical unprofiled401.849TPS are not substituted. No analyzer execution on the live profile or heavy CPU work is authorized by merely preparing this script.

Independent bounded CPU review: interval pieces form a disjoint temporal partition and SQL sorts intervals before per-key union; family unions may overlap and are not summed as GPU-global occupancy. SDK clock offset is applied once to HTTP boundaries only. Absolute band/layer/token metadata remains observed rather than inferred from fixed counts.

A concrete authority gap was fixed: tracked cohort marker `Thread_Id` is now required, retained in output, and must identify ONE host execution owner. Multiple tracked cohort hostthreads fail closed because rank/latest-start temporal selection cannot establish which thread launched a kernel. Tiny CPU selftest covers rejection of overlapping scopes from another thread. This does not turn temporal intersections into launch correlation: kernels crossing phase scopes remain split by elapsed time, with no producer ownership or critical-path claim. No full trace was read during review.
