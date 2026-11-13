# Concurrent workspace admission during Pi serving

The November 13 follow-up Pi run reached 132,781 prompt tokens while another
request was running at roughly 42k context. This exposed a concurrency defect
in the preceding history-growth fix and a separate cache-reclamation gap.

## Observed failure

The long request selected a 139,264-token workspace profile after declining
262,144-token geometric growth. The memory receipt showed zero swapped bytes,
full resident expert baseline coverage, about 20.71 GB available and 20.86 GB
required for the host reserve plus unallocated execution obligations.

At 10:26:01 Eastern, the retry log changed the pending history target from
139,264 to 49,152 while the long request still required 132,781. The shorter
request's decode slice was calling the same backend admission method. The
previous fix's retry code used that caller's requirement rather than the
requirements of all requests sharing the workspace. The long request then
selected 139,264 again, creating repeated conflicting admission attempts.

Separately, the pressure policy deliberately protected cold KV checkpoints
when pressure came only from an unmaterialized workspace reservation. That
prevents idle cache churn. During a live admission attempt, however, the
reservation is actual demand: preserving cold checkpoints while refusing to
materialize the workspace can prevent inference from progressing.

Pi PID 1284084 was verified and stopped after these issues were identified.
Evidence is under `state/qualification/pi-workspace-owner-20261113/`, outside
tracked source.

## Changes

The sequence engine rebuilds a workspace-demand summary from every active
slot and every pending prompt before either bulk-prefill or gathered execution
calls admission. It takes the maximum required history and the union of image
workspace requirements. A shorter decoder therefore cannot lower a concurrent
prompt's admission target. Rebuilding the summary also removes cancelled
requests' requirements rather than retaining a stale global maximum.

Cold checkpoint reclamation still ignores idle reservation-only pressure.
During an active workspace materialization, fresh moderate or severe pressure
may reclaim an old checkpoint through the existing scheduler path. The existing
path selects reclaimable cache entries, preserves live sequence ownership and
queues eligible disk persistence. It does not unload baseline experts, reduce
host reserves or permit swap.

## Validation

The fast tests cover the observed mixed 132,781/42,378-token demand, monotonic
aggregation within a live cohort, image requirements, cancellation by rebuilding
the cohort, and cold-cache reclamation only for a live materialization with fresh
telemetry. Existing random history-boundary coverage remains enabled.

Native validation results are appended after deployment. Long-context cold
prefill and first-use allocation-metadata sizing remain performance limitations;
this change addresses conflicting admission requirements and reclaim policy.
