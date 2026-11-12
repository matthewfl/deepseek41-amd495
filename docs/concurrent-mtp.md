# Concurrent serving and MTP

The native server shares immutable DSpark draft weights while keeping request
state, target KV pages, proposal/acceptance state and mutable feature history
independent. Python validates the launch configuration; the native scheduler owns
requests and bounded numerical execution. See [the design](design.md) and
[architecture](ARCHITECTURE.md) for the surrounding ownership model.

## Configuration and qualified scope

The defaults `model.mtp = true` and `server.concurrency = 2` select the measured configuration.
The runtime prepares the draft from the same official checkpoint, derives its
memory requirements and admits it alongside expert coverage, execution workspaces
and the host reserve. No second serving process or manually imported draft is
required. Launch manually with `scripts/serve.sh` from the repository root.

The schema accepts up to four slots. MTP qualification covers two slots; a
separate [four-stream 400K qualification](context400k-four-streams.md) passes with
MTP disabled to retain the full expert baseline. That run witnesses actual
four-row target decode batches at 10.264 aggregate tokens/s. It does not qualify
four-slot MTP or a per-stream throughput floor for arbitrary prompts. Current
64K TPS figures are for one active request with two slots configured. Concurrent
cold/continued HTTP screens, two actual decoders, cancellation followed by a new
request and strict shutdown have separate passing evidence in STATUS.md (archived: `docs/STATUS.md`).
Those screens do not establish a fixed throughput floor per concurrent stream.

## Request and execution ownership

- Each slot owns its committed position, pending token, RNG/sampler, proposal
  width state and compatible KV/feature history.
- The scheduler advances bounded rounds and yields between them. Request token
  budgets count committed output, never rejected proposals.
- Verification reserves private touched pages and bounded state. Only accepted
  prefixes commit; rejected KV, observations and outputs roll back.
- A sampled bonus token can be pending execution. Continuation accounting must
  preserve that distinction rather than inventing an already evaluated KV row.
- Prefix reuse shares complete immutable pages and copies a private partial tail,
  with bounded compressor, indexer, HC and Engram state restored consistently.
- Expert upgrades publish independently of KV. There is no per-sequence expert
  precision ledger and no KV rewrite when an expert version changes.
- Cancellation drains execution leases and leaves slots and shared owners usable.
  Cache/scratch retirement precedes backend/provider detach.

Speculation does not make every operation concurrent. Shared execution resources
are serialized through an owning domain; fairness and state isolation are distinct
from parallel kernel throughput. Partial-residency fallback keeps expert demand
loading correct under pressure rather than assuming every capture can replay.

## Repeating the functional screen

With the normal server already running, start with short distinct conversations:

```sh
python tools/qualify_concurrency.py --context-tokens 1024 --deadline 120 \
  --require-speculation --output state/concurrent-smoke
python tools/qualify_concurrency.py --context-tokens 1024 --deadline 120 \
  --require-speculation --continue-from state/concurrent-smoke \
  --output state/concurrent-smoke-continued
```

The qualifier checks separate markers, prefix accounting, complete responses and
observed concurrency. The continuation must restore each conversation's own state;
it is not a cold-prefill benchmark. See the acceptance runbook (archived: `docs/concurrent-serving-acceptance.md`)
for the behavioral contract and longer-context procedure. Tests and benchmarks
use the shared GPU lock; do not overlap them with another GPU owner.

The original implementation plan, preserved in the development archive (archived: `docs/archive/README.md`), records the
milestones and earlier failures. Its historical guards and pending statements do
not describe the current implementation.
