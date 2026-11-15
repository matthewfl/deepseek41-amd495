# Configuration

Copy `config/example.toml` to `config/local.toml`, set `model.checkpoint` to the
complete official checkpoint directory, then run `scripts/serve.sh`. Paths are
relative to the configuration file; `~` is expanded. The local configuration is
ignored by Git. `--check` checks the schema without loading a model.

The defaults enable image support with the two-slot MTP text profile. Historical
text throughput measurements used `model.vision = false`; the extra image workspace
can select a smaller prefill tier. See [image qualification](vision.md). A minimal configuration needs
only the official checkpoint path; MTP and two serving slots are enabled unless
explicitly changed. Startup prepares and validates both target and draft data.

| Setting | Default | Meaning |
| --- | --- | --- |
| `model.checkpoint` | Required | Official safetensors directory, retained for native expert upgrades. |
| `model.vision` | `true` | Prepare the official BF16 image artifact. Load encoder weights on demand and retire after 60 image-free seconds; image requests use AR. |
| `model.mtp` | `true` | DSpark speculative decoding; `false` selects autoregressive execution. |
| `model.vocab_lookup` | `"binary"` | Binary shortlist of 1,024 rows, reranked with original BF16 weights. `"exact"` evaluates the full head. |
| `model.indexer_lookup` | `"exact"` | Exact compressed-history scoring. `"binary"` is an explicit experimental alternative. |
| `model.indexer_candidates` | `16384` | Candidate budget for the experimental binary indexer; ignored by exact indexing. |
| `model.speculation_min_probability_ratio` | `1.0` | Strict greedy acceptance. Values below one explicitly permit near-tie, non-greedy proposals and require MTP. |
| `model.prepared_model`, `model.hot_index` | Empty | Explicit prepared imports; ordinary startup owns preparation from the checkpoint. |
| `server.host`, `server.port` | `"127.0.0.1"`, `8142` | HTTP listen address. Use a trusted network or an authenticated reverse proxy when exposing it. |
| `server.context` | `73728` | Per-sequence capacity, including generated tokens. |
| `server.chunk` | `8192` | Requested prefill chunk ceiling; admission can select a smaller execution chunk. The image example requests 2048 and may admit a 1280-row fallback. |
| `server.threads` | `32` | CPU thread limit. |
| `server.concurrency` | `2` | Configured serving slots; supported range 1–4. Published rates use one active request. |
| `adaptive.state` | `"../state"` | Server-owned prepared artifacts, checkpoint catalog and expert candidates. |
| `cache.directory` | `<adaptive.state>/kv-cache` | Best-effort disk spill and restart reuse for idle native prefixes. Empty string disables disk spill. |
| `cache.ttl_hours` | `24` | Idle retention in RAM and disk; 8 is supported, 0 disables expiry. Actual use refreshes retention; probes do not. |
| `cache.disk_budget_mb` | `131072` | Disk budget in MiB, additionally bounded by actual free space. |

## Context storage and continuation caching

The context setting is a per-request limit, including generated tokens. A 450k
limit does not preallocate a 450k buffer for every slot. Paged KV backing starts
small, grows as histories need it, and can shrink while idle when retained page
references permit it. Active sequence state stays pinned.

Completed text conversations retain resumable checkpoints, including their
consumed generated tokens and MTP feature tails. A longer compatible request can
reuse a saved prefix; it does not need to match the whole old request. Checkpoint
transport groups compressed history in 512-token chunks. Rolling compressor and
MTP state make checkpoint boundaries meaningful: arbitrary offsets are not
advertised as resumable states. Image prefixes remain excluded until their cache
identity includes the images.

Cold checkpoints spill when cache slots or physical capacity are needed, or when
fresh Linux telemetry reports real memory pressure. Background readers and
writers handle NVMe; queued restores leave existing decoders running. Temporary
allocation denial queues a retry while preserving a completed read. A missing,
corrupt or incompatible entry can be recomputed. Persistence is best effort,
including at shutdown; power loss can discard recent state.

For an eight-hour cache with a 32 GiB disk allowance:

```toml
[cache]
ttl_hours = 8
disk_budget_mb = 32768
```

Retention expiry releases idle RAM checkpoint owners rather than merely removing
lookup metadata. Reclaiming physical backing can wait for an idle engine or for
other references to its high pages to retire. Execution headroom is still
reserved conservatively; this does not promise that every freed byte immediately
becomes an expert upgrade. `/props` exposes retention, and `/metrics` exposes
disk loads, writes, failures, pending bytes and enqueue pressure.

For a live shared-head regression against an otherwise idle server:

```sh
python3 tools/qualify_native_cache.py shared-prefix --output /tmp/ds41-shared-prefix.json
```

Use a new output path on each run. This seeds a fresh system head, starts two
different questions together, and requires the same cached head, two observed
active requests, and no disk imports that could hide a RAM-sharing failure.
The `seed` and `restore` phases of the same tool qualify disk reuse across a
server restart; they require `--seed-report` to preserve the actual conversation.

## Quality and experimental choices

`vocab_lookup="exact"` is useful for comparison with the complete head. The
qualified binary head is approximate even though its shortlist reranking uses
original BF16 rows. Compact experts are also quantized. Neither strict
speculation nor exact indexing makes the entire model full precision.

The binary history indexer and near-tie acceptance are retained for experiments,
but neither demonstrated a better qualified configuration. Near-tie acceptance
currently requires full logits, whose cost can outweigh additional accepted
outputs. See [indexer results](binary-indexer-results.md) and
[near-tie qualification](speculation-near-tie-acceptance.md).

The strict MTP/two-slot/exact-indexer profile selects paired B2/qcap3, shared
paged maps, seed read-ahead, five-way attention splitting, static norm mirrors,
batched vocabulary scans and admitted HIP replay. Other serving modes retain
their own policy. These implementation choices are centralized in
`tools/server.py` and `tools/amd495_defaults.py`; inherited experimental backend
variables are sanitized before launch. Developer qualification tools have
explicit diagnostic overrides, recorded in their provenance.

Memory residency adapts to Linux pressure; there is no fixed expert-memory
budget to tune. The baseline remains pinned while memory allows. Under extreme
pressure, demand loading can make a request slow instead of silently using an
unavailable expert. The optional [user service](systemd.md) is installed for manual starts on this machine; automatic startup is not enabled.

## Serving diagnostics and transport limits

`DS41_TRACE_REQUESTS=1` enables expensive serial message inspection and draft
token-string observation. It is off by default. Supported `LUCE_PPP*` and
`LUCE_STALL_TOOL_PREFIX` values are validated once at startup; invalid values
fail before native model loading. These legacy environment names remain for
compatibility.

HTTP request reads have a 60-second total deadline, independent of inference
duration. Synchronous transport writes have a 30-second total deadline; the
native scheduler uses buffered non-blocking output. The listener caps active
HTTP handlers at 128. Dashboard event subscribers are separate, capped at 32
with at most 256 KiB of pending output each.
