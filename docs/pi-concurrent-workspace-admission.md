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

All 127 CPU checks passed. The cohort-demand test additionally checks 10,000
seeded random four-request cohorts for order independence and safe retry bounds.

The deployed server, PID 1306555 at source `63a12027`, passed the native concurrent
boundary test:

| Request | Prompt tokens | Cached tokens | New tokens prefilled | First output | Total request |
|---|---:|---:|---:|---:|---:|
| Long request with peer decoding | 133,738 | 133,737 | 1 | 28.05 s | 28.52 s |
| Continued long request with peer decoding | 133,749 | 133,741 | 8 | 1.80 s | 2.24 s |

The independent 42,378-token peer produced 26 payload events during the test;
metrics observed two simultaneous active requests. Its client was deliberately
cancelled after qualification, and the server completed cancellation normally.
No server memory was swapped.

The actual admission logs retained a 133,753-token live-history requirement,
selected 139,264 history, and retried rows 512 → 256 without lowering history to
the peer's context. At 10:47:04 the scheduler reclaimed the cold 42,377-token
checkpoint and queued disk persistence; its 142.4 MB frame was written by the
cache worker in 0.07 seconds. The peer's live sequence remained usable after its
cold checkpoint was removed. Admission then completed normally.

The roughly 28-second first-output delay includes first-use metadata sizing.
Peer decoding pauses during that sizing. This remains a performance limitation;
these four-output-token requests validate admission and continuation, not decode
throughput. Cold prefill and bulk-prefill queue fairness are also separate work.

Repeat against an otherwise idle server:

```sh
python3 tools/qualify_workspace_boundary.py --peer-context 42378 \
  --output state/qualification/new-concurrent-boundary.json
```

A disk prefix may make the long request quick; without that prefix the test
performs a full long prefill. The whole-run deadline defaults to 30 minutes.
