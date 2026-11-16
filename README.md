# DS4.1 adaptive runtime

A Linux inference server for **DeepSeek-V4.1-Flash-1017 on AMD gfx1151**, built for a 192 GB unified-memory machine. One repository owns checkpoint preparation, HIP execution, HTTP serving, expert residency and background refinement.

The ordinary `ds41` profile keeps one ready resident version per expert: less-used experts can use IQ1_S, while frequently selected experts receive native checkpoint FP4. Replacements prepare asynchronously, publish at execution boundaries, and release the previous payload after GPU readers finish. Linux memory pressure controls the available residency budget. [Adaptive-tier qualification and limits](docs/adaptive-expert-tier-results.md) records the current work; bounded Pi qualification is complete.

| Earlier four-sequence 64K qualification | Result |
| --- | ---: |
| Pooled sustained decode | **17.0245 tokens/s** |
| Pooled full prefill | **506.338 tokens/s** |
| Lowest individual prefill | **503.015 tokens/s** |

Each sequence had 65,536 freshly prefilled tokens and 256 outputs. Decode pools 1,020 post-prefill outputs over 59.9136 seconds. Two slots were configured, with one active request. The margin above 17 is only 0.14%; this is a workload result, not a guarantee for every prompt or concurrent stream. [Benchmark details](docs/benchmarks.md).

The latest warmed single-request tests reached **422 prefill tokens/s at 64K** and **460 at 128K**, with native FP4 selection shares of 30.6% and 33.2%. These adaptive-mixture results follow a scheduling correction; they are not pure 2-bit versus pure 4-bit comparisons. [Current measurements, memory costs and limitations](docs/performance-wrapup-2026-11-16.md).

A separate **four-stream 400K-context test** passed with MTP disabled: **10.264
aggregate sustained decode tokens/s** (about **2.567 per stream**), with retained
KV and no swap or expert-load waits. Fresh cold prefill was serialized and took
68.19 minutes for all four prompts. [Configuration, results and limits](docs/context400k-four-streams.md).

The latest **four-stream 128K prefill** measured **569.632 aggregate prompt
tokens/s** without tracing: 524,288 fresh tokens in 920.398 seconds, with zero
cached prefix. A previous run reached 573.333 tokens/s. The **1000 TPS target
remains unmet**, and performance optimization is currently paused. These results
retain activation precision, adaptive policy and balanced power mode.
[Current profile](docs/current-four-stream-profile.md) ·
[Performance status and next steps](docs/performance-handoff.md).

V4.1 PNG/JPEG image inputs are implemented and tested through the HTTP API.
The BF16 encoder loads on demand and unloads after 60 idle seconds. Typical
512-pixel image answers took 3.2–3.8 seconds; streamed image descriptions ran
at about 13 tokens/s. Image requests use autoregressive decoding.
[Image usage, results and limits](docs/vision.md).

The text throughput results above predate image support and the ordinary profile’s adaptive IQ1/FP4 residency. They used `model.vision = false`. Images reserve additional workspace and can change the selected prefill tier; these historical rates have not been requalified for the current default.

## Quick start

Read [setup](docs/setup.md) first for ROCm, memory locking, storage and the official checkpoint download. From the repository root:

```sh
python3 -m venv .venv
.venv/bin/pip install -r tools/preparation-requirements.txt
scripts/check.sh
scripts/build.sh
cp config/example.toml config/local.toml
```

Edit the checkpoint path. The public defaults enable images and select the two-slot profile: `model.mtp = true`, `server.concurrency = 2`, exact indexing and `speculation_min_probability_ratio = 1.0`.

```sh
scripts/serve.sh --check
scripts/serve.sh
```

Idle text conversations keep reusable prefixes in RAM and spill cold checkpoints
under `state/kv-cache` by default, with 24-hour idle retention. Disk restore runs
in the background while existing clients decode. Set `ttl_hours = 8` in `[cache]`
for shorter retention, or `directory = ""` to disable disk spill. Context capacity
is a limit: physical KV storage grows with actual history rather than allocating
the maximum upfront. [Cache settings and limits](docs/configuration.md#context-storage-and-continuation-caching).
[Serving acceptance](docs/serving-acceptance.md) records the 1–10-client matrix,
native restart restores, shared-head regression and coding-client checks.

First startup prepares the official safetensors checkpoint; later starts reuse compatible artifacts. Preparation is locked and restartable. No separate quantizer checkout or experiment binary is needed. `--check` validates the schema only. Serving starts manually. An optional [systemd user service](docs/systemd.md) wraps the same launcher; on this machine it is installed for manual starts without boot enablement.

```sh
curl http://127.0.0.1:8142/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"ds41","messages":[{"role":"user","content":"Explain how a KV cache works."}],"max_tokens":128,"temperature":0,"stream":true}'
```

For real coding-client regression testing, see the [pi-in-the-loop test](docs/pi-acceptance.md),
which checks file edits, tool continuations and decode throughput. Cached
continuations now [bulk-prefill their new suffix](docs/evidence/cached-suffix-bulk-20261112/README.md),
with explicit execution-path and prefill-latency regression gates. The
[expert-churn soak](docs/expert-churn-test.md) additionally unloads higher-precision
expert copies during a continued coding session and fails on any expert disk wait;
the qualified ten-minute run completed 914 demotions at 22.64–23.41 decode TPS.

One server also exposes `ds41-fast-1bit` and `ds41-fast-2bit` with compact expert
preferences and separate cache/evidence policies. [Usage](docs/fast-serving.md)
and [qualification results](docs/fast-serving-results.md) explain their formats
and limits. The current 4K tests show no material speedup over `ds41`.

## How it works

- **Server-owned preparation:** validates checkpoint ranges and tokenizer metadata, builds IQ2_XXS gate/up and Q2_K down compact experts, and preserves supported native nonexpert values and scales.
- **Adaptive residency:** pinned expert versions follow observed routing and Linux memory pressure. Ready IQ1/native-FP4 replacements preserve coverage without permanent fallback copies; old graph readers retain their own leases. Explicit ledgers account for weights, workspace, metadata and retained state. Engram remains disk-backed with asynchronous reads.
- **Paged speculation:** native DSpark proposals, exact history indexing and strict target verification preserve rollback-safe KV and learning journals.
- **Less repeated work:** shared maps, block-wise traversal, split-KV attention, fused routing, static norm mirrors and independent vocabulary scan batching.
- **Admitted HIP replay:** bounded executable caches retain resident weight proofs while supporting dynamic expert-table updates.

The qualified profile uses an approximate binary vocabulary shortlist followed by original BF16 reranking. Strict acceptance verifies against the configured target; it does not recover an omitted vocabulary candidate. Full-logit consumers retain full projection. The compact expert baseline is also quantized. [Precision and quality limits](docs/benchmarks.md#precision-and-quality).

[Setup](docs/setup.md) · [Benchmarks](docs/benchmarks.md) · [Design](docs/design.md) · [Architecture](docs/ARCHITECTURE.md) · [Configuration](docs/configuration.md) · [Optimizations](docs/optimizations.md) · [Documentation](docs/README.md)

CPU checks load no model or GPU. Optional GPU fixtures and benchmarks are separate targets. Modified GGML source, rocWMMA and JSON headers are included. [Third-party provenance](third_party/lucebox-origin.json).

## License

Project code is licensed under Apache-2.0; see [LICENSE](LICENSE) and [NOTICE](NOTICE). Bundled components retain their own notices. Model weights are separate and follow the official checkpoint license.

Historical raw captures and prototype probes are preserved in the
[research archive](docs/archive.md); develop retains the full research tree.
