# Expert rollback administration

The normal HTTP listener exposes a small administration API to TCP peers on
loopback only. `Host`, proxy and forwarded-address headers do not grant access.
Run the client on the server itself, or use a trusted local tunnel. There is no
API for choosing a file path, artifact identifier or arbitrary replacement.

First inspect an expert's current version and rollback availability:

```sh
curl http://127.0.0.1:8080/admin/experts/0/12
```

Request the recorded previous version using the observed version as an
optimistic concurrency check:

```sh
curl -X POST http://127.0.0.1:8080/admin/experts/rollback \
  -H 'Content-Type: application/json' \
  -d '{"layer":0,"expert":12,"expected_version":7}'
```

An accepted request returns HTTP 202 and a numeric `operation`. It only queues
bounded control work; the existing background/idle owner loads and publishes
the expert. No model generation is needed to make progress. Poll its status:

```sh
curl http://127.0.0.1:8080/admin/experts/rollback/3
```

States include `queued`, `loading`, `capacity_deferred`, `ready`, `persisting`,
`published`, `cancelled`, `stale` and `failed`. `persisting` means runtime
publication has occurred but its durable commit is still pending; it is not a
successful terminal state. A later version change may make an operation stale.

Malformed input or an unavailable rollback target returns 400; stale version
returns 409; a full bounded operation queue returns 429; unknown operation
returns 404. Unsupported backends return 501 and an unavailable native registry
returns 503. Nonloopback peers receive 403. Check the operation state after 202;
acceptance does not promise successful publication or durable completion.

For a bounded manual acceptance check, choose a specific expert that already
reports `rollback_available: true`, then run:

```sh
python3 tools/qualify_rollback.py --url http://127.0.0.1:8142 \
  --layer 0 --expert 12 --deadline 600 --output rollback-result.json
```

This changes that expert's selected compact version: it sends exactly one POST
using the version it just read. It does not choose an expert, generate traffic,
repeat a rollback, or restart the server. An empty recorded `previous_id` means
the canonical baseline. The JSON records the original expert state, submitted
operation, polling history, final expert state, health/readiness and fresh
zero-swap memory snapshots. Exit zero requires `published` (durable commit
complete), the exact recorded target resident with an advanced version, and
healthy serving. `persisting`, cancellation, stale versions, errors and timeout
remain inconclusive and return nonzero. A transport failure after POST may have
queued work; inspect the saved operation/server state before taking further
action. This proves live rollback, not cold-restart restoration or model quality.
