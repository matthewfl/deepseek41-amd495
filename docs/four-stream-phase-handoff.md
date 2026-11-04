The authenticated four-slot, 401408-token cohort profile uses separate bulk-prefill and gathered-decode phases. This keeps the configured capacity and all canonical KV, compressor state, prefix checkpoints and feature tails. Existing decoders wait until queued bulk prefixes finish; the scheduler still processes cancellation between bounded asynchronous prefill slices.

Before bulk work, the engine fences and deletes the complete gathered runtime. During bulk work it returns explicit deferred decode rows, without consuming pending tokens or changing RNG/history/features. A cancelled asynchronous stager child also delays the handoff until its physical owners retire. After importing the completed prefix and resetting the stager, the engine fences and retires the model prefill workspace and static graph arenas before gathered execution resumes.

The allocation proof keeps every prefill host/metadata allowance summed, including worker-stack and allocator residual allowances. Only native prefill ownership and the fully retired target bundle receive an exclusivity credit:

```
old execution floor             11202691072
native prefill                  4236910592
target graph/history/control    4191576064
credit = min(native, target)    4191576064
new execution floor             7011115008
fixed workspace                 5635694592
total mandatory workspace      12646809600
```

The 364777472-byte kernel pool, shared HC, draft graphs, canonical paged cache, target feature/session owners and the existing opaque allowances remain charged. The 8 GiB host guard is unchanged. Startup and materialized readmission recompute the same policy and fail closed on a mismatch.

The actual tiny HIP engine fixture passed in 4.68 seconds. It warms a decoder before admitting a second bulk request, verifies absence of gathered runtime owners during prefill, checks exact KV/features/RNG on every deferred row, and compares final output/cache/features/sample payloads with serial references. This is lifecycle and ownership evidence; full-model physical admission still needs its fresh pressure sample.

The complete metadata receipt is in `tests/fixtures/four-stream-steady-cohort-workspace-metadata.json`. The prior 3108-topology graph proof remains valid because the operator builders did not change; this policy changes the lifetime relationship between their owners.


The receipt above is the phase-only v4 policy. The subsequent optional HILO
allocation union retains the full native kernel pool and adds 413,696 bytes,
without increasing prefill host/metadata or changing the phase credit. Current
derived floor is 7,011,528,704 bytes and total workspace 12,647,223,296 bytes;
see [the union proof](four-stream-hilo-allocation-union.md). The historical
JSON receipt remains unchanged rather than relabeling it as a newer GPU run.

Writable feature windows have a separate cache admission watermark. The loader
publishes the existing mandatory plan's per-slot feature bytes times the slot
count (31457280 bytes for four slots). This does not add to the bank capacity
or hold a duplicate reservation. Optional gathered graphs preserve that free
slack, and consumers request selective derived-graph reclamation before prefix
restoration, feature seeding/capture and a missing writable-window allocation.
Prefix payloads and canonical pages are not eviction targets. Slot retirement
already releases the writable feature and MTP session owners; restored prefix
features remain immutable aliases until the writable window is created.
