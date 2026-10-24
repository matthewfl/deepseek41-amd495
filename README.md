# DS4.1 adaptive runtime

A standalone AMD495 (`gfx1151`) DeepSeek-V4.1-Flash runtime. This repository owns
HTTP serving, native execution, expert residency, quantization and idle refinement.
The native code incorporates the existing Lucebox/GGML work directly; building or
launching does not use another checkout or a preserved experiment binary.

The qualified four-sequence 64K suite measured **17.0245 TPS pooled decode**
and **506.34 TPS pooled prefill**, with every individual prefill above
**503.01 TPS**. This meets the 17/500 target. The manual strict MTP profile now
selects the measured adaptive two-token proposal configuration, exact indexing,
binary vocabulary lookup and admitted HIP replay. Target precision, acceptance
and power settings were preserved.

The suite uses four preselected repeated-corpus contexts, each exactly 65,536
fresh tokens and 256 outputs. Decode excludes each prefill-supplied first token;
the separate continuation check is excluded. Two slots were configured, with
one active request. The 0.14% decode margin is narrow and does not guarantee the
same rate on other prompts or concurrent streams. See the
[qualified results and audit](docs/performance/blockwalk-diverse64k-qualified-evidence.md)
and [750/20 analysis](docs/performance-750-20-analysis.md).

An earlier optional binary-indexer trial measured **495.65 / 12.12 / 12.98 TPS**, with higher
speculative acceptance and a changed token stream. Its isolated scoring pipeline
is slower and broader quality is unqualified, so **exact indexer mode remains
the default**. See the [indexer experiment](docs/binary-indexer-results.md) and
[current status](docs/STATUS.md) for provenance, continued/concurrent serving,
memory-pressure behavior and qualification limits.

[Documentation](docs/README.md) · [Design](docs/design.md) ·
[Current status](docs/STATUS.md) · [Latest profiling analysis](docs/performance-750-20-analysis.md)

## Build and check

Requires Linux x86-64, CMake 3.24+, Ninja, a C++20 compiler, ROCm/HIP with
hipBLAS/hipBLASLt, SQLite3, OpenSSL, liburing development files, and Python 3.11+.
Pinned rocWMMA and JSON headers and the modified GGML source are included.
No model download or network fetch occurs during configuration/build.

```sh
scripts/check.sh       # CPU tests; no model or GPU execution
scripts/build.sh       # native AMD495 HTTP binary: build/server/ds41-server
```

The supported CMake switches are `DS41_BUILD_SERVER`, `DS41_BUILD_TESTS` and
`DS41_SANITIZE`, plus optional `DS41_BUILD_GPU_TESTS` and
`DS41_BUILD_BENCHMARKS`. Backend implementation settings live in
`cmake/AMD495.cmake`. GPU fixtures and benchmarks are never run by the build.

## Manual HTTP serving

```sh
cp config/example.toml config/local.toml
# Set the official checkpoint location. Leave prepared imports empty.
python3 -m venv .venv
.venv/bin/pip install -r tools/preparation-requirements.txt
scripts/serve.sh --check
scripts/serve.sh
```

There is one configuration schema and one launcher. Paths in TOML resolve relative
to the configuration file. `--check` validates the schema only; it does not certify
that model artifacts exist or inference works. Normal startup checks inputs and
uses only the binary built in this repository. Stop with Ctrl-C; no autostart is
installed. Historical `DS41_PROFILE`, external binary paths and experimental shell
flags are not a supported configuration interface.

The included native HTTP implementation provides `/health`, `/v1/models`,
`/v1/chat/completions` and streaming responses. The example leaves MTP disabled; set `model.mtp = true` and
`server.concurrency = 2` for the measured configuration. The machine-local
`config/local.toml` uses those qualified settings.

## Code map

- `runtime/src/server/`: HTTP transport, request scheduling and token streaming.
- `runtime/src/deepseek4/`: model loading/execution, KV state, adaptive expert
  registry, sample collection and worker-owned candidate evaluation/quantization.
- `runtime/src/common/`: memory owners, pressure/workspace accounting and I/O.
- `runtime/deps/llama.cpp/ggml/`: integrated graph operations, codecs and GPU kernels.
- `runtime/src/checkpoint/` and `runtime/include/ds41/`: bounded official-checkpoint reader.
- `tools/`: official checkpoint cataloguer and the single configuration/launch boundary.
- `tests/`: checkpoint, codec, policy, ownership and executor fixtures.

[System design](docs/design.md) ·
[Architecture and boundaries](docs/ARCHITECTURE.md) ·
[Cleanup scope and remaining consolidation](docs/CLEANUP.md) ·
[Third-party provenance](third_party/lucebox-origin.json)

The earlier Python serving engine, experiment scripts, chronological notebooks
and raw records have been removed from the active tree. They remain recoverable
from Git history and the local external archive; they are not runtime dependencies.
Performance claims apply to the named binary and workload; current qualification
and its limitations are recorded in [STATUS.md](docs/STATUS.md).

## Optional native checks

GPU fixtures are separate from CPU tests and default off. To compile them without
running them, configure `DS41_BUILD_GPU_TESTS=ON` and build `ds41-gpu-tests`.
They are registered with the `gpu` CTest label. When explicitly run, the runner
shares an exclusive `~/.cache/ds41-gpu.lock` with the manual server launcher
and other worktrees. `DS41_GPU_LOCK` can override that path when coordinating
with other jobs. Busy-lock skips are reported as skips.
The optional `ds41-bench-mixed-ffn` target is an operator benchmark, not a model
quality or end-to-end throughput test.

## HTTP throughput measurement

With the manual server already running, run one bounded, single-stream sample:

```sh
python3 tools/benchmark.py --context-tokens 65536 --output-tokens 64 \
  --output state/benchmark-64k.json
```

The client uses the server tokenizer to size the prompt, requests streaming usage,
and reports cold prefill, committed-token decode, time to first token and total
latency. Its whole-run deadline is at most ten minutes. A cached prompt, truncated
stream or early EOS does not qualify as a complete target sample. The default
corpus is a repeated synthetic engineering paragraph; use `--prompt-file` for a
representative corpus. This is a throughput check, not a model-quality evaluation.

The JSON artifact also retains the request messages and generated text. To test
actual conversation reuse, continue that artifact rather than repeating its
original prompt:

```sh
python3 tools/benchmark.py --context-tokens 65536 --output-tokens 128 \
  --continue-from state/benchmark-64k.json --output state/continuation-64k.json
```

Continuation mode requires a reported cache hit. `decode_sample_complete` can
qualify decode at the requested context while `cold_prefill_sample_complete`
remains false; cached work never qualifies the cold prefill target.

## Checkpoint preparation

Initial preparation validates a bounded safetensors catalog, constructs the official
Engram hash/tokenizer metadata, and creates IQ2_XXS gate/up plus Q2_K down expert
baselines. Non-expert BF16 tensors remain BF16; FP8 projections retain their original
E4M3 codes and E8M0 scales in the existing MXFP8 execution layout.
Engram remains FP8 plus its original scales, interleaved into disk-backed rows.
Preparation reports progress, resumes at completed tensor boundaries after
interruption, and atomically publishes a checkpoint-identified artifact manifest.
Subsequent starts reuse compatible artifacts. This path has synthetic CPU coverage,
real-checkpoint metadata/layout validation and completed full-model startup with
a cold 64K inference request. Memory-pressure recovery and concurrent serving
have separate qualification evidence in [STATUS.md](docs/STATUS.md); the single-active rates do not establish
a per-stream concurrent throughput floor.

The same preparation component also builds an independent native MTP artifact
from the checkpoint's `mtp.*` tensors. It retains official expert FP4 values and
scales through an exact MXFP4 layout repack, preserves FP8/BF16/F32 elsewhere,
and ties the main token embedding and output head at execution time. Preparing
this artifact does not itself enable speculation or prove an MTP speedup; runtime
admission and speculative verification require separate qualification.
