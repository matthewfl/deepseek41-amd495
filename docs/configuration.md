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
