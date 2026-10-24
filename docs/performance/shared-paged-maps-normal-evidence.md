# Normal q3 shared-map qualification: goal remains unmet

Run `decode17-q3-exact-replay-router-pinned-blocking-sharedmaps-v1` completed normally on master2841091, 2026-10-24T14:58:31.894462Z–15:06:17.222150Z. Cold prefill509.0467 TPS passes500; cold decode14.5768 fails17; continued decode17.41245 passes17. `passed=true` establishes functional completion; `target_met=false` is authoritative.

Configuration matches blocking-v1's exact indexer, fixedq3, map buckets1, pagedHEAD1/splits5, direct indexer1, draft shortlist1024, admitted arena/replay/router1, reference QAT0/linear1/inputRMS0, strict ratio1 and live expert publication. New policy is shared maps1. Hardware/OS power settings were unchanged by this test; earlier baseline predates the user's fixed power configuration, further limiting attribution.

All four current executable/library hashes match recorded run hashes. GDB exit0, all request exits0, ready/final VmSwap0; HIP device0 verified blocking flags4. No SDK was active. Perf attached at15:06:04.214826Z,10.908ms after continued timed case ended, and sampled only the additional diagnostic request; clean flush, no forced kill. Terminal replay counters (12captures/137replays/0fallbacks) include this diagnostic and cannot be presented as timed-only counts. Timed owner snapshot shows57 publications,39hot versions/846,028,800bytes, zero load failures; ready owner snapshot is invalid, so no ready-to-timed publication delta is asserted.

Source/configuration proof of actual execution: `DeepSeek4PagedTargetRound::verify` invokes `run(count,true)`; this passes observations, bucket_history=false and hybrid=nullptr into gathered_step. q3 and q1 fallback satisfy the<=5 guard, while recorded private environment is1. Successful verification therefore executes the shared-owner/deduplicated-input branch; there is no silent alternate-path fallback. Normal logs have no direct shared execution counter or byte marker. Maintained OFF/ON tests establish bitexact component behavior, not this run's per-step counts.

## Per-round observations versus blocking-v1

| Phase | Metric | Baseline | Shared maps |
|---|---|---:|---:|
| Cold | rounds / emitted speculative tokens |53 /127|56 /127|
| Cold | accepted / proposed |74 /105|71 /110|
| Cold | Engram worker READ ms |9.423509|11.258411|
| Cold | exposed Engram WAIT ms |6.032962|10.959518|
| Cold | full_set ms |10.848472|11.657875|
| Cold | full_set excluding exposed WAIT ms |4.815509|0.698357|
| Continued | rounds / emitted speculative tokens |24 /63|24 /63|
| Continued | accepted / proposed |39 /47|39 /47|
| Continued | Engram worker READ ms |3.754667|5.027333|
| Continued | exposed Engram WAIT ms |1.819083|4.708042|
| Continued | full_set ms |6.756292|5.355458|
| Continued | full_set excluding exposed WAIT ms |4.937208|0.647417|

Map-related setup reduction is visible: residual full_set falls4.12–4.29ms/round. This is a compound residual, not a dedicated map timer. Reduced preparation lead can expose asynchronous I/O that was previously overlapped, but READ time also increases; no exclusive causal assignment is justified. READ is worker time and must not be added to WAIT or round wall time. Cold yield falls2.396→2.268tokens/round, and hot roster differs (baseline49versions/921,231,360bytes). These prevent attributing the end-to-end throughput difference solely to maps or I/O. Continued equal acceptance/yield offers a cleaner comparison but remains a single uncontrolled run.

The adjacent JSON preserves exact case clocks, summaries, replay scopes, owner snapshots and hash checks. Baseline artifact mismatch against current executable/base library is expected after rebuilding; it does not invalidate its historically recorded hashes. No isolated speedup or goal completion is claimed.
