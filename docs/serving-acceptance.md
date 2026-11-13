# Serving fairness and continuation-cache acceptance

Validated on the AMD495 machine on 12 November 2026. The tested server had four
active slots, a 460,800-token context limit, MTP and image support enabled, strict
speculative acceptance, and the existing binary vocabulary shortlist. Software
power mode was balanced; the chassis setting was unchanged. These changes do not
alter expert quantization, attention precision or model arithmetic.

The context limit is not an upfront allocation for every request. Physical KV
backing grows with admitted histories. Idle retirement can shrink it when retained
page references permit. Active histories remain pinned.

## Fairness under concurrent clients

Each scenario started an established decoder, then submitted additional clients,
including a long newcomer requiring about 8.2k prompt tokens. Every request asked
for 96 outputs. The test counts real text/reasoning/tool payloads, excluding
heartbeats and role-only events. Its gates were a two-second inter-payload gap
and a 300-second scenario deadline.

| Clients | Completed requests | Largest payload gap | Longest first-payload wait |
| ---: | ---: | ---: | ---: |
| 1 | 1 | 0.281 s | 3.41 s |
| 2 | 2 | 0.365 s | 29.28 s |
| 3 | 3 | 0.397 s | 38.61 s |
| 4 | 4 | 0.492 s | 45.45 s |
| 5 | 5 | 0.584 s | 52.00 s |
| 6 | 6 | 0.571 s | 56.04 s |
| 7 | 7 | 0.540 s | 62.24 s |
| 8 | 8 | 0.537 s | 85.36 s |
| 9 | 9 | 0.516 s | 88.64 s |
| 10 | 10 | 0.546 s | 91.31 s |

All 55 requests completed. Established decoders continued producing payloads
while newcomers awaited prefill or a slot. First-payload waits include queue and
prefill time: four active slots do not mean ten clients decode simultaneously.
The test establishes progress for these workloads, not a universal latency bound
or preemption of an indefinitely long generation.

Long prefill yields at completed layer boundaries. Startup prepares the bounded
history/row metadata classes so a newcomer does not spend seconds sizing its
first graph on the serving owner. Pending disk reads run on a reader thread;
writer enqueue is bounded and never waits for NVMe.

## Disk restart reuse and physical RAM sharing

Ten independent 2,048-token conversations with 32-token outputs seeded the cache.
After a deliberate restart, three concurrent continuations selected an old,
middle and recent conversation:

| Check | Result |
| --- | --- |
| Restored completed prefix | 2,079 tokens per request |
| New prefill | 11 tokens per request |
| Measured disk loads | 3 |
| Load failures / blocked enqueues | 0 / 0 |
| Continuation wall time | 7.10–8.05 s |

The startup scanner found 20 frames, about 391 MB. Native logs confirmed three
actual file reads. This was not a RAM-only hit reported as disk recovery.
Afterward the physical KV pool shrank to 64 pages, 47,284,224 bytes, with a
58-page retained floor.

A separate fresh system-head test then ran two different questions concurrently.
Both reused the same 2,473-token RAM checkpoint and prefilled only 9 or 10 tokens.
Two active requests were observed and disk-load counters remained zero. Thus a
new conversation can share a compatible head without matching the old whole
request, and the test cannot pass by loading separate copies from disk.

This test exposed and fixed an old graph-addressing guard that prohibited all
cross-slot page aliases. Sealed history pages may now share physical storage at
the same logical coordinates. Every page written during the gathered step remains
exclusive to its slot; readers cannot alias another slot's writer in either lane
order. Prefix tails use the pool's existing copy-on-write handling. CPU tests
cover the reported maps and 1,000 randomized two-to-four-slot layouts.

Snapshots transport compressed history in canonical 512-token chunks, plus
rolling state and a complete MTP feature tail. Resumption uses valid checkpoint
boundaries, not arbitrary offsets lacking that state. Disk files currently hold
whole checkpoint frames; this is not a content-addressed deduplicating disk store.

## Coding continuations and capture regression

The real pi client completed three successive tasks: repair addition, add clamp,
and add filtered summation. It edited files, ran tests and passed independent
behavioral checks. Per-task decode rates were 22.51, 22.64 and 22.31 tokens/s,
above the existing 17 TPS gate. Cached continuations also passed their bulk-suffix
execution and prefill-rate guards. These are short interactive conversations,
not new 64k-context throughput measurements.

A fresh 34,084-token prompt with 32 outputs produced a completed checkpoint at
exactly 34,115 tokens. Its continuation restored that exact position successfully.
The `adaptive prefill capture requires one fenced preferred-version layer slice`
error did not recur. The capture fix retains a small overlap when a causal slice
would otherwise contain fewer than six effective rows; it preserves the fence
and version-lease checks. Synthetic tests also cover grid residues and state
continuity.

## Thinking and retention

DS41 thinking controls validate none/low/medium/high/max aliases, native numeric
effort values, explicit thinking switches and budgets. Invalid types/ranges return
400 before model work. Rendering tests check model-facing values; live Chat and
Responses requests checked acceptance and separate reasoning output. This does
not claim a measured answer-quality difference between effort levels.

`cache.ttl_hours` defaults to 24 and accepts 8, or 0 to disable expiry. Actual
restore hits refresh RAM retention; candidate probes do not. Expiry retires both
policy entries and engine payload owners, while preserving in-flight reservation
incumbents and credits. Disk retention survives a clean restart. Corrupt,
incomplete or incompatible frames are safe misses; durability is best effort.

Linux pressure and capacity requests can spill cold checkpoints through policy
rather than silently deleting their payloads. The pressure hook consumes fresh
background telemetry and ignores reservation-only headroom shortfalls. Temporary
host-buffer or adoption admission denial queues a retry; completed reads retain
their allocation across retries. No disk wait is introduced on the inference
owner by those retry paths.

Conservative execution reservations still limit optional expert headroom. Physical
KV shrink can wait for the engine to become idle or for high page references to
retire. Image prefixes remain excluded from token-only caching.

## Reproduction and evidence

- `scripts/check.sh`: 124 CPU tests passed, including ownership, transport,
  retention, pressure, alias validation, corruption and serving lifecycle cases.
- The broader model-free Python run passed 277 tests; 15 optional cases were
  skipped. The cleaned master tree passed both this run and the full CPU check.
- `tools/qualify_fair_serving.py`: use `--clients 1 2 3 4 5 6 7 8 9 10` and inspect
  per-client payload gaps rather than aggregate throughput.
- `tools/qualify_native_cache.py`: `seed` / `restore` test native disk recovery;
  `shared-prefix` tests concurrent RAM head sharing with a fresh nonce.
- `tools/qualify_pi.py`: real file-edit/tool-loop acceptance with decode and
  cached-prefill gates; run against an otherwise idle server.

The live matrix, coding and exact-position checks ran on the preceding cache
integration revision. The final shared-page guard was verified on the rebuilt
native server; it changes address validation, not arithmetic. RAM-expiry and
allocation-denial edge cases use deterministic CPU/HTTP fixtures.

Detailed local artifacts are retained in
`state/qualification/serving-fairness-20261112` and the serving-fairness evidence
archive. See [configuration](configuration.md) for defaults and operational limits.

## Repository state after acceptance

The implementation is merged locally into master and develop. Their production
runtime and launcher sources match; master has the curated public tree and
develop retains the research material. Historical branch tips have archive tags,
and the three unused worktrees and merged feature/performance branches were
removed. Raw captures and unreferenced prototype probes remain recoverable from
Git and a local archive; see [archive access](archive.md).

The live service passed a final arithmetic/API smoke request after cleanup.
It remains running and linked for manual control. Automatic startup is off.
The cleanup changed documentation, test fixtures and research files; production
sources match the native-tested shared-prefix revision.

## Follow-up: real concurrent coding agents

A later two-agent Pi session exposed slow 128-row bulk prefill, delayed final
prompt rows, and missing Responses thinking events. See
[the regression investigation](pi-agent-prefill-regression.md) for the observed
424-second prefill waits, source fixes and the completed native regression suite covering fresh requests,
shared-prefix requests, and two 26k–28k requests after idle. The earlier short-prompt matrix should not be
read as qualification of this larger concurrent coding workload.
