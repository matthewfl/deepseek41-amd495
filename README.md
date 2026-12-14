# DeepSeek 4.1 adaptive runtime for AMD495

Run **DeepSeek-V4.1-Flash-1017 or 1214 on a 192 GB AMD gfx1151 unified-memory machine**, without keeping the entire checkpoint in RAM. This standalone Linux server prepares the official checkpoint, runs inference through HIP, serves an HTTP API, and manages its own expert representations and memory budget.

The distinguishing feature is **adaptive expert precision**: spend memory on the experts your requests actually use, rather than choosing one fixed low-bit quantization for every expert. This is a research runtime with measured serving results. Inference is specialized for gfx1151; the NPU is not used.

## What makes it different

- **Experts adapt to the workload.** Initial compact experts provide coverage. Frequently used experts can be promoted to the checkpoint's native FP4 representation; colder experts can move to IQ1 to make room. The server tracks usage and samples expert inputs, evaluates compact candidates, and can refine them during idle time. Local expert reconstruction metrics guide this process; they are not a whole-model quality guarantee.
- **Replacement is asynchronous.** A ready resident expert serves inference while a replacement is prepared in the background. Publication happens at execution boundaries; old allocations remain alive until GPU readers finish. The ordinary resident path does not wait for an expert upgrade from NVMe. Under extreme memory pressure, a fully evicted expert can require a slow recovery load.
- **Memory follows Linux pressure.** Expert residency competes with pinned model state, workspaces, KV and other host applications. The runtime accounts for these owners and adjusts residency rather than requiring a fixed expert-cache size. Engram lookup tables remain disk-backed with asynchronous reads. A lower precision version provides coverage where keeping native FP4 would exceed memory.
- **One project owns the lifecycle.** Start from official safetensors; the server creates and reuses compatible prepared artifacts itself. There is no external quantizer checkout, separate inference engine or model-specific launch-script collection.
- **Serving is part of the runtime.** OpenAI-style chat completions, streaming, tool use, native MTP/DSpark speculative decoding, reusable text prefixes, paged KV and background disk checkpoint restore are integrated. PNG/JPEG image support loads its BF16 encoder on demand.

[Design](docs/design.md) · [Architecture](docs/ARCHITECTURE.md) · [Adaptive tiers and qualification](docs/adaptive-expert-tier-results.md)

## Precision: native where useful, compact where necessary

“Mostly unquantized” would be misleading. **The official expert weights are already FP4.** Native here means their checkpoint representation, not BF16 or FP32 experts. This runtime adds lower-bit expert representations to fit the memory budget and restores native FP4 for selected experts as capacity permits.

| Expert representation | Role | Approximate effective bits per weight |
| --- | --- | ---: |
| Official native FP4 and scales | Higher-fidelity resident experts | 4.25 |
| IQ2_XXS gate/up and Q2_K down | Initial compact coverage | 2.25 |
| IQ1_S | Smaller fallback for colder experts | 1.56 |

These tiers apply to routed expert weights. They do not mean the entire model, activations or KV are converted to one or two bits. Non-expert tensors use the supported checkpoint/baseline formats; storage, compute and accumulation precision are separate concerns. The preparation recipe preserves supported BF16 and native FP8 data rather than applying the expert recipe to the whole network.

All 15,360 experts in native FP4 would require approximately **289 GB for their payload alone**. The memory saving comes from mixed resident expert tiers and disk-backed Engram, not from claiming the full model fits uncompressed. Native usage is measured as a fraction of **expert selections**, not the fraction of all weights in RAM. Recent warmed prefill tests used native FP4 for 31–33% of selections; another workload exceeded 50% after adaptation. There is no promised native fraction for arbitrary prompts or memory pressure.

The default vocabulary path also uses an approximate binary shortlist with original BF16 reranking. Set `model.vocab_lookup = "exact"` to use the full head. The indexer defaults to exact selection, and speculative acceptance defaults to strict verification against the configured target. These choices do not establish equivalence to an uncompressed reference model. [Precision and quality limits](docs/benchmarks.md#precision-and-quality).

## Before you start

| Requirement | Tested configuration / planning guidance |
| --- | --- |
| Inference hardware | AMD gfx1151, Linux x86-64, 192 GB unified RAM with sufficient GPU access to shared memory |
| GPU stack | Serving results used ROCm 7.2.4; clean build also checked on 10.1.0. HIP, rocBLAS, hipBLAS and hipBLASLt development packages are required. |
| Build tools | CMake ≥3.24, Ninja, C++20 compiler, Python 3.12+ |
| Native libraries | SQLite3, OpenSSL Crypto, liburing and libjpeg development packages |
| Storage | Fast local NVMe; allow **at least 1.2 TB free** for a fresh source download, prepared artifacts and working headroom |
| Permissions | Access to `/dev/kfd` and a render device; **unlimited memlock** for the serving user |

The source checkpoint is about 510 GB and prepared target/draft artifacts add roughly 375 GB. Keep the source after preparation: native expert promotion and provenance validation still use it. RAM demand depends on context, concurrency, images and host pressure. Smaller-memory machines and other GPUs have not been qualified.

[Setup](docs/setup.md) includes root package commands, GPU groups and memlock configuration. Build and serve as an ordinary user after those prerequisites are installed.

## Download, build and run

### 1. Get the code and Python dependencies

```sh
git clone https://github.com/matthewfl/deepseek41-amd495.git ds41-adaptive-runtime
cd ds41-adaptive-runtime
python3 -m venv .venv
.venv/bin/pip install -r tools/preparation-requirements.txt
.venv/bin/pip install huggingface_hub
```

GGML, rocWMMA and the other vendored source dependencies are included. No recursive submodule initialization or sibling checkout is required. The explicit checkout directory above also matches the optional systemd unit.

### 2. Download the official checkpoint

```sh
.venv/bin/hf download deepseek-ai/DeepSeek-V4.1-Flash-1017 \
  --local-dir models/DeepSeek-V4.1-Flash-1017
```

This downloads the full official repository, including model configuration, tokenizer and indexed shards. Keep all files from one revision; add `--revision <commit>` for an immutable download. This public checkpoint does not currently require a token. If access policy changes, authenticate with `.venv/bin/hf auth login`; credentials are not part of the runtime configuration. Model weights have their own license.

### 3. Build and configure

```sh
export PATH="/opt/rocm/bin:$PATH"
export CMAKE_PREFIX_PATH="/opt/rocm"
scripts/build.sh
cp config/example.toml config/local.toml
```

In `config/local.toml`, set:

```toml
[model]
checkpoint = "../models/DeepSeek-V4.1-Flash-1017"
```

Edit the existing `[model]` section rather than adding a second one. Paths resolve relative to the TOML file, so `../models` means the checkout's `models` directory. Model downloads, local configuration and generated state are ignored by Git.

The example enables MTP and images, requests 2,048-token prefill chunks, configures two slots and caps each sequence at 73,728 tokens including generated output. For text-only use, set `vision = false` in `[model]`; larger text prefill chunks can be requested with `chunk = 8192` in `[server]`. Actual execution is subject to memory admission. [Configuration](docs/configuration.md) documents the settings and limits; the example is not a reproduction of every benchmark below.

### 4. Start manually

```sh
scripts/serve.sh --check
scripts/serve.sh
```

`--check` validates the configuration schema only. First startup validates and converts the official checkpoint, then loads the model and checks execution workspaces. **Preparation can take substantial time; later process startup still takes several minutes.** Compatible completed artifacts are reused. Do not delete the source checkpoint or modify its shards while the server is preparing or running.

In another terminal, wait for readiness and make a request:

```sh
curl --fail http://127.0.0.1:8142/ready
curl --fail http://127.0.0.1:8142/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"ds41","messages":[{"role":"user","content":"Explain how a KV cache works."}],"max_tokens":128,"temperature":0,"stream":true}'
```

The readiness endpoint returns HTTP 503 until inference is ready; it may be unreachable earlier during loading. Stop with **Ctrl-C**. Binding defaults to loopback; use authentication and access controls in a reverse proxy if exposing the API. An optional [systemd user service](docs/systemd.md) runs the same launcher; manual setup does not enable boot startup.

For 1214, download `deepseek-ai/DeepSeek-V4.1-Flash-1214` into `models/DeepSeek-V4.1-Flash-1214` and run `scripts/serve.sh --config config/example-1214.toml` after building. This configuration uses `state/1214` for its prepared model and cache. Stop one server before starting the other on the same host and port. See the [pinned download and matched 8K/64K results](docs/checkpoint-1214-plan.md#initial-benchmark-results).

Text prefixes are reused in RAM, and cold compatible checkpoints can spill under `state/kv-cache` for restart reuse. The default idle retention is 24 hours with a 128 GiB disk budget, also bounded by free disk space. Physical KV backing grows with actual history rather than preallocating maximum context for every slot. [Caching behavior](docs/configuration.md#context-storage-and-continuation-caching).

## Measured performance

Results are workload-specific measurements on the 192 GB gfx1151 machine with unchanged balanced power policy. They come from different revisions and configurations, not one combined benchmark or a guarantee for a fresh default launch.

| Scenario | Prefill | Decode / scope |
| --- | ---: | --- |
| Warmed adaptive request, 64K | **422 tokens/s** | 30.6% native FP4 selections; single request |
| Warmed adaptive request, 128K | **460 tokens/s** | 33.2% native FP4 selections; single request |
| Earlier four-corpus 64K suite | **506 tokens/s pooled** | **17.02 tokens/s sustained decode**; one request at a time, historical precision mix unrecorded |
| Four concurrent fresh 128K streams | **570 tokens/s aggregate** | Historical cohort result; not four times the single-stream rate |

The recent single-request results followed a fix separating prefill scheduling boundaries from the request's computation endpoint. Their native shares are measured, not all-4-bit or all-2-bit model labels. Cold memory funding can substantially reduce first-request throughput. The 1,000 aggregate TPS four-stream goal has **not** been demonstrated. [Current performance report and evidence](docs/performance-wrapup-2026-11-16.md) · [Benchmark methods and quality limits](docs/benchmarks.md).

A separate MTP-off capacity test retained four 400K conversations at 10.26 aggregate decode tokens/s, but cold prefill took 68 minutes; it is a capacity result, not an interactive speed promise. [400K results](docs/context400k-four-streams.md). Image inputs have separate [usage and qualification](docs/vision.md); text results are not image benchmarks.

## Validation and development

```sh
scripts/check.sh
```

CPU checks build without ROCm, model weights or a GPU. Native and optional GPU validation are documented in [setup](docs/setup.md#optional-gpu-validation). `DS41_BUILD_JOBS` controls build parallelism; the default is 32, and a smaller value is useful on other hosts.

[Contributing](CONTRIBUTING.md) · [Documentation index](docs/README.md) · [Serving acceptance](docs/serving-acceptance.md) · [Coding-client test](docs/pi-acceptance.md) · [Expert-churn test](docs/expert-churn-test.md)

The additional `ds41-fast-1bit` and `ds41-fast-2bit` aliases prefer compact experts and use separate cache/evidence policies; the names are format preferences, not exact bit counts. They did not show a material speedup in the recorded 4K tests. See [usage](docs/fast-serving.md) and [results](docs/fast-serving-results.md). Historical experiments are indexed in [the archive](docs/archive.md).

## License and provenance

Project code is **Apache-2.0**, with modified Lucebox/GGML execution code and retained third-party notices. See [LICENSE](LICENSE), [NOTICE](NOTICE) and [source provenance](third_party/lucebox-origin.json). Model weights are downloaded separately and follow the official checkpoint's license.
