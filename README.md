# DeepSeek V4.1 adaptive runtime

Experimental implementation of the [adaptive runtime plan](docs/ADAPTIVE_RUNTIME_PLAN.md) for the AMD 495. Preserve official BF16/FP8/FP4 encodings, stream Engram from NVMe, and use native MTP with a dynamically sized expert cache. The intended server supports live expert promotion, server-owned idle requantization, multiple streams and an OpenAI-compatible HTTP API.

Implementation is in progress. An experimental exact-FP4 text target now generates tokens; adaptive serving, MTP and the HTTP API are not finished. The qualified Lucebox baseline remains in `/home/llm-server/llm-lab` and is unchanged.

Current performance work uses a Lucebox-derived native engine with runnable compact
experts and background official FP4 upgrades: **11.765 strict decode TPS** and
**484.56 prefill TPS** at 65,553 uncached input tokens. Decode clears the first
target; prefill optimization continues. This is not native-checkpoint quality
approval or completion of MTP, baseline reclamation and online quantization.
See [latest measurements and execution contract](docs/DECODE_FIRST_EXECUTION.md).

Manual launch of that experimental path (stop with Ctrl-C):

```sh
DS41_PROFILE=bootstrap-adaptive DS41_PREFILL_Q2_MMB=1 DS41_DEBUGGER=none \
  scripts/start-lucebox-decode.sh
```

Memory admission may reject startup if the required host/MTP reserves are unavailable.

See [implementation status](docs/IMPLEMENTATION_STATUS.md) for requirements, evidence and outstanding work. Build/test commands and source-catalog usage are added with their implementation.

## Build and component tests

Requires CMake, a C++20 compiler, SQLite3/OpenSSL development libraries and Python 3. All are present on the current host.

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build -j32
ctest --test-dir build --output-on-failure
```

## Index the official checkpoint without conversion

```sh
python tools/build_catalog.py \
  --checkpoint /home/llm-server/llm-lab/models/DeepSeek-V4.1-Flash-1017 \
  --revision 1bae0e1088993b9b82de08f59de5be5a34e42170 \
  --source-record /home/llm-server/llm-lab/records/ds41-1017/official-download.json \
  --output cache/official-1017.sqlite
build/ds41-expert-probe cache/official-1017.sqlite main 0 0 3
build/ds41-expert-probe cache/official-1017.sqlite mtp 2 127 2
```

The catalog is a derived local cache, excluded from Git. Existing catalogs require explicit `--replace`. This tool will become an in-process server initialization capability; requiring users to run it manually is not the final serving design.

## Exercise native expert caching and release

```sh
build/ds41-cache-probe cache/official-1017.sqlite
cmake -S . -B build-asan -G Ninja -DCMAKE_BUILD_TYPE=Debug -DDS41_SANITIZE=ON
cmake --build build-asan -j32
ctest --test-dir build-asan --output-on-failure
```

The cache core currently owns CPU payload buffers. It supports async loading, immutable version leases, explicit publication/snapshots, deduplication, cancellation and budget shrink. The lower-tier promotion tests use synthetic representations; native GPU kernels, actual FP1/FP2 quantization, MTP and HTTP token generation remain to be implemented.

## Native precision component validation

```sh
python3.12 -m venv .venv-reference
.venv-reference/bin/python -m pip install -r requirements/reference.txt
.venv-reference/bin/python tests/check_native_torch.py --fixture build/ds41-native-fixture
cmake -S . -B build -DDS41_GPU_PROBES=ON
cmake --build build --target native-gpu-probe -j32
flock -n /home/llm-server/llm-lab/run/suite.lock timeout 600 \
  build/ds41-native-gpu-probe cache/official-1017.sqlite w1
```

Use `w2` or `w3` for the down/up projection checks. GPU probes are explicit manual commands; they are not started by the CPU test suite or any service. See `docs/NATIVE_OPERATOR_CONTRACT.md` for the official activation/scale semantics and `records/native-gpu-w*.json` for the real-weight checks. The current kernels are numerical reference components, not a completed serving engine.

## Native PyTorch bridge (component integration)

The existing ROCm Python environment can be used with private missing ABI libraries, leaving system packages and the original environment unchanged:

```sh
python3 tools/bootstrap_native_python.py
cmake --build build --target native-ffi native-expert-probe ds41_store_ffi -j32
flock -n /home/llm-server/llm-lab/run/suite.lock timeout 600 \
  scripts/native-python.sh tests/check_native_ffi.py --fixture build/ds41-native-fixture
flock -n /home/llm-server/llm-lab/run/suite.lock timeout 600 \
  scripts/native-python.sh tests/check_official_expert.py \
    --catalog cache/official-1017.sqlite --probe build/ds41-native-expert-probe
```

Set `DS41_TORCH_PYTHON` to select another compatible ROCm Python interpreter. The current wrapper defaults to the existing local `llm-lab/envs/vllm-qwen27` interpreter. These commands validate native operators and the original official Expert implementation; they do not launch a token server or claim full-model throughput. The bridge now includes reference attention/HC/KV operations and passes small random-weight original-Transformer prefill/decode checks; released-checkpoint target loading is described below. No service is installed or started.

The execution-host loader and NVMe-backed embedding are in `python/ds41_checkpoint.py`. `NativeCheckpoint.tensor(..., max_bytes=...)` requires an admitted size and preserves source bytes through bounded chunks. `NativeCheckpoint.linear(...)` loads a native FP4/FP8 projection. `DiskEngramEmbedding` provides bounded concurrent lookup with no resident table parameters. Aggregate model/GPU admission remains to be connected; these modules are not a complete model server.

`python/ds41_gpu_experts.py` adds the exact-FP4 GPU expert pool and `CachedMoE` adapter. It uses native asynchronous CPU loading, explicit GPU payload reservations, pinned leases and completion events, with LRU retirement and optional allocator reclaim. The released two-token MoE test passes using a two-expert cache for 11 selected experts. This pool is a component of the future adaptive runtime; mixed tiers and the aggregate model/KV/memory governor remain pending.

## Released target correctness runner

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DDS41_GPU_PROBES=ON
cmake --build build --target native-ffi ds41_store_ffi native-expert-probe -j32
flock -n /home/llm-server/llm-lab/run/suite.lock timeout 600 \
  scripts/native-python.sh tools/smoke_target.py --catalog cache/official-1017.sqlite
```

This is a foreground correctness smoke with a small 8 GiB expert cache, 128-token context limit and no MTP/vision. It generated `Paris.` and EOS for the included prompt. It is eager reference execution, not a performance recommendation or an HTTP server. `python/ds41_model.py` assembles the target and provides reset/position/unload handling. Full adaptive-plan work remains in progress.


## Compiled-region qualification

`TargetRuntime(..., compiled_math=True)` or `set_compiled_math(True)` enables
fullgraph Inductor expert/RMS regions. This is partial compilation, with CPU
cache policy and reference attention/HC outside the graphs. The short released
model screen retains exact logits but shows no speedup; it is not a recommended
performance configuration. Experimental HC fusion fails whole-target fidelity
and is disabled by default. See the implementation status and saved diagnostics.

Run the qualification explicitly (compilation may take longer than timed work):

```sh
flock -n /home/llm-server/llm-lab/run/suite.lock \
  scripts/native-python.sh tests/check_compiled_target.py \
    --catalog cache/official-1017.sqlite
```

`tools/profile_target_decode.py --catalog cache/official-1017.sqlite` records a
warm one-token eager profile and native matrix dimensions. The saved
`records/target-decode-trace.json.gz` can be opened in Perfetto.


## Independent request state

`TargetRuntime.create_context()`, `activate_context(key)` and
`release_context(key)` provide independent KV/history while sharing model
weights and the expert pool. Calls remain serialized on the owning CUDA stream.
Switch to another context before releasing one; context zero is the retained
default. `context_budget` bounds resident request-buffer payloads, separately
from the still-pending aggregate memory governor. This is not an HTTP launcher.

```sh
PYTHONPATH=python .venv-reference/bin/python tests/check_contexts.py
flock -n /home/llm-server/llm-lab/run/suite.lock timeout 600 \
  scripts/native-python.sh tests/check_target_contexts.py \
    --catalog cache/official-1017.sqlite
```


The internal serving scheduler is `python/ds41_scheduler.py`, with the native
owning-thread adapter in `python/ds41_serving_backend.py`. It supports bounded
round-robin requests, cancellation and slow-consumer retirement. This stage is
greedy text execution; the manual HTTP adapter is described below.

```sh
flock -n /home/llm-server/llm-lab/run/suite.lock timeout 600 \
  scripts/native-python.sh tests/check_serving_scheduler.py \
    --catalog cache/official-1017.sqlite
```


## Manual HTTP text server

```sh
./scripts/serve.sh --max-context 2048 --expert-gib 32
```

The server runs in the foreground at `http://127.0.0.1:8041`; stop it with Ctrl-C.
It holds the shared lab GPU lock. Nothing is configured to launch automatically.
`GET /ready` returns 503 during model loading and 200 once ready. `GET /metrics`
returns JSON scheduler counters. One model/cache serves all admitted requests.

```sh
curl http://127.0.0.1:8041/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"ds41-adaptive","prompt":"The capital of France is","max_tokens":8,"temperature":0,"stream":true}'
```

Chat uses `/v1/chat/completions` with `messages` and the official DeepSeek chat
encoding. `/v1/models` lists `ds41-adaptive`. JSON and SSE, usage counts, concurrent
requests and disconnect cancellation have passed a live standard OpenAI-client
check. Supported generation is currently greedy text only (`temperature=0`,
`top_p=1`, `n=1`). Sampling, stop strings, tools, reasoning and images are explicit
errors; the complete adaptive serving plan is still unfinished. CPU reference
operations also make this a development server, not a good-TPS release.

Run transport tests in the existing ROCm Python environment:

```sh
scripts/native-python.sh -m unittest discover -s tests -p test_http.py -v
```

Pinned transport/client versions are in `requirements/serving.txt`; they are
already installed in the current private environment. The live-check script
expects an explicitly launched test server on port 18041 with context >=128.


The serving backend now enables a pressure controller by default. It polls Linux
and GPU headroom between steps, shrinks the expert cache, pauses prefetch and
rejects new work during pressure, then recovers capacity gradually. `/metrics`
includes its latest decision and allocation counters. Existing requests preserve
exact expert precision. Long prefills are currently non-preemptible, so this is
not yet complete pressure protection or exact aggregate workspace admission.

```sh
flock -n /home/llm-server/llm-lab/run/suite.lock timeout 600 \
  scripts/native-python.sh tests/check_memory_controller.py \
    --catalog cache/official-1017.sqlite
```

The component test injects pressure against real expert allocations without
loading the full model. It checks actual allocator release, pinned lifetimes,
continued demand loading, admission rejection and missing telemetry handling.


## Compact expert codec component

```sh
cmake --build build --target ds41_quantize_ffi native-ffi -j32
flock -n /home/llm-server/llm-lab/run/suite.lock timeout 600 \
  scripts/native-python.sh tests/check_fp2_gpu.py \
    --catalog cache/official-1017.sqlite
```

`python/ds41_quantize.py` adapts the reused ROCmFP2S quantizer and exposes a real
2.5-bit/weight expert representation with direct GPU execution. It is disabled
in default serving. Its first real-expert screen saves 41% payload but has
substantial local approximation error and no kernel speedup; it is groundwork
for calibration and adaptive residency, not an accepted quality configuration.
See implementation status and `third_party/rocmfpx/README.ds41.md` for semantics,
provenance and remaining work.


`python/ds41_quantization_service.py` now provides bounded asynchronous expert
preparation and a checksummed atomic sidecar restart cache. It reuses canonical
source weights, deduplicates jobs, supports administrative pause and applies a
disk quota. Successful preparation does not certify quality or activate a GPU
tier; default HTTP serving remains native-only pending adaptive policy wiring.

```sh
flock -n /home/llm-server/llm-lab/run/suite.lock timeout 600 \
  scripts/native-python.sh tests/check_quantization_service.py \
    --catalog cache/official-1017.sqlite
```

This CPU-only real-source check exercises generation, shared-job cancellation,
restart reuse and pause before publication. No conversion script or root package
installation is required for the service component.


## Live expert versions (experimental integration)

The pool can now hold explicit native FP4 and compact FP2S revisions under one
shared budget. Immutable precision snapshots survive GPU eviction; background
staging preserves the old version until an owner-boundary publication. Pressure
pauses staging. `TargetRuntime(..., sidecars=SidecarStore(path))` enables this
infrastructure; explicit `precision_snapshot` fixes the expert view across calls.
Default HTTP serving remains native-only, pending automatic quality-gated policy.

```sh
flock -n /home/llm-server/llm-lab/run/suite.lock timeout 600 \
  scripts/native-python.sh tests/check_live_versions.py \
    --catalog cache/official-1017.sqlite
flock -n /home/llm-server/llm-lab/run/suite.lock timeout 600 \
  scripts/native-python.sh tests/check_target_versions.py \
    --catalog cache/official-1017.sqlite
```

The first test checks real coexisting expert versions, blocked-load continuation,
transition budget failure and snapshot reload. The second checks a genuinely
routed compact expert and exact native replay/promotion. Its mixed logits drift
substantially; these are mechanics checks, not an approved quality configuration.


The precision diagnostic now includes centered logits, KL, total variation and
layer/routing propagation rather than relying on raw logit NMSE or one unchanged
top token. It confirmed real distribution drift from the initial compact expert
on the short prompt. Automatic demotion remains disabled.

```sh
PYTHONPATH=python .venv-reference/bin/python tests/check_quality_metrics.py
flock -n /home/llm-server/llm-lab/run/suite.lock timeout 600 \
  scripts/native-python.sh tools/diagnose_precision_drift.py \
    --catalog cache/official-1017.sqlite
```

The tracing command loads the model once and captures bounded short-prompt CPU
layer tensors; it is a numerical diagnosis, not a TPS benchmark.


## Optional actual-input collection

```sh
./scripts/serve.sh --sample-mib 256 --sample-every 1024
```

Sampling is off unless enabled. One bounded reservoir serves all request contexts;
request-based training/validation splits, retained-input deduplication and
per-expert limits support future held-out calibration. Pressure pauses collection
and can clear it. Counts are available in `/metrics.backend.samples`; raw vectors
are not exposed there. Collection alone does not approve a quantized version.
Normal-rate overhead still needs benchmarking.

```sh
PYTHONPATH=python .venv-reference/bin/python tests/check_sample_capture.py
flock -n /home/llm-server/llm-lab/run/suite.lock timeout 600 \
  scripts/native-python.sh tests/check_target_samples.py \
    --catalog cache/official-1017.sqlite
```

The full-model check uses deliberately dense sampling, validates retained split
separation and reproduces all logits with sampling disabled. It is not a TPS or
quantization-quality benchmark.


## Held-out calibration audit

`python/ds41_calibration.py` now drives bounded native feature extraction,
asynchronous activation-weighted quantization and complete-expert held-out
comparison. It rejects insufficient/leaking/stale samples, checks older/recent
cohorts and never authorizes serving publication by itself. The first real-input
candidate improves error modestly but remains too inaccurate under the configured
local limit; default serving precision is unchanged.

```sh
flock -n /home/llm-server/llm-lab/run/suite.lock timeout 600 \
  scripts/native-python.sh tools/calibrate_actual_inputs.py \
    --catalog cache/official-1017.sqlite --collect-seconds 240
```

The audit loads the model once, collects bounded public-prompt samples and focuses
on an expert with adequate independent-request coverage. It is not a TPS or global
model-quality benchmark. Normal serving does not automatically run this audit.


## Optional exact FP8 register tiling

```sh
./scripts/serve.sh --native-linear-kernel fp8_tiled
```

This changes FP8 matrix scheduling while preserving packed formats and tested
output bits. A short warm full-target A/B/B/A screen improved prefill from 2.76
to 2.98 TPS and decode from 1.62 to 1.71 TPS, with identical logits and no expert
loads. These are small-context results; throughput remains far below the goal.
FP4 dispatch stays unchanged, and the default is still `reference`. This option
currently cannot be combined with `--compiled-math`.

```sh
flock -n /home/llm-server/llm-lab/run/suite.lock timeout 600 \
  scripts/native-python.sh tests/check_target_tiled.py \
    --catalog cache/official-1017.sqlite
```


## Request transaction rollback

`begin_transaction()`, `rollback_transaction(handle)` and
`commit_transaction(handle)` preserve request buffers and a frozen precision
view. Checkpoint payload shares the context budget; reset/release invalidate old
handles. Provisional input sampling is suppressed. This is groundwork for native
DSpark/MTP, whose draft weights and acceptance loop are not loaded yet.

```sh
PYTHONPATH=python .venv-reference/bin/python tests/check_context_checkpoints.py
flock -n /home/llm-server/llm-lab/run/suite.lock timeout 600 \
  scripts/native-python.sh tests/check_target_transactions.py \
    --catalog cache/official-1017.sqlite
```

The full-model check verifies wrong-branch and partial-failure recovery with exact
logit replay. Small original-model checks additionally cover window wrap and
compression ratios 0/1/2. These are correctness checks, not speculation speedups.

### Experimental native MTP HTTP backend

```bash
./scripts/serve.sh --mtp --max-context 2048 --expert-gib 96 --context-mib 512
```

This opt-in greedy backend loads the native draft weights (about 7 GiB beyond
main-model/expert/context storage) and verifies proposed blocks with the target.
It retains the original target control math; compiled control math is currently
incompatible. The separate experimental controlled profile is not selected:
it regressed a factual smoke despite passing its replay checks. The existing completion/chat JSON and SSE endpoints
are unchanged. Only accepted target tokens count toward the requested output
limit. Two real interleaved adapter requests match ordinary target output;
full MTP HTTP streaming, pressure and 1/2/4-stream qualification are still pending.
The flag is experimental and does not promise a speedup on every prompt. Launch
manually in the foreground; no service/autostart is installed.

### Experimental grouped expert prefill

```bash
./scripts/serve.sh --expert-prefill-gemm --expert-gib 96 --expert-prefill-workspace-mib 128
```

This opt-in uses grouped BF16/F32 GEMM with ordered accumulation for initial
FP4 expert prefill. Checkpoint weights stay packed FP4; decode stays native.
It retains the original control math and requires uncompiled execution.
A synchronized 128-token screen measured 3.84 versus 3.28 warm prefill TPS,
with identical tested distributions. This is a small quality/performance screen,
not general context/quality acceptance. The workspace setting limits logical
operator payload; existing model/KV/FFN storage and allocator/library workspace
are separate. Combined with `--mtp`, this launcher passes a real standard-client
JSON/SSE, two-stream and cancellation-cleanup smoke at 128-token context. Broader
quality, latency and pressure-stress qualification remain pending. No default or
automatic startup is changed.
