# DS4.1 adaptive runtime

A standalone AMD495 (`gfx1151`) DeepSeek-V4.1-Flash runtime. This repository owns
HTTP serving, native execution, expert residency, quantization and idle refinement.
The native code incorporates the existing Lucebox/GGML work directly; building or
launching does not use another checkout or a preserved experiment binary.

**Implementation is incomplete.** The existing fast executor and adaptive worker
are consolidated here, but automatic initial quantization of the official
checkpoint is not yet connected to server startup. Existing prepared IQ2/Q2 model
imports remain an explicit temporary compatibility path. They are not the final
checkpoint-to-serving workflow. See [current status](docs/STATUS.md).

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
`DS41_SANITIZE`. Backend implementation settings live in `cmake/AMD495.cmake`.

## Manual HTTP serving

```sh
cp config/example.toml config/local.toml
# Set the official checkpoint location and, temporarily, explicit prepared imports.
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
`/v1/chat/completions` and streaming responses. Its full adaptive/concurrent behavior
still needs end-to-end qualification. MTP is not enabled by this configuration.

## Code map

- `runtime/src/server/`: HTTP transport, request scheduling and token streaming.
- `runtime/src/deepseek4/`: model loading/execution, KV state, adaptive expert
  registry, sample collection and worker-owned candidate evaluation/quantization.
- `runtime/src/common/`: memory owners, pressure/workspace accounting and I/O.
- `runtime/deps/llama.cpp/ggml/`: integrated graph operations, codecs and GPU kernels.
- `src/` and `include/ds41/`: bounded official-checkpoint reader and cache primitives.
- `tools/`: official checkpoint cataloguer and the single configuration/launch boundary.
- `tests/`: checkpoint, codec, policy, ownership and executor fixtures.

[Architecture and boundaries](docs/ARCHITECTURE.md) ·
[Cleanup scope and remaining consolidation](docs/CLEANUP.md) ·
[Third-party provenance](third_party/lucebox-origin.json)

The earlier Python serving engine, experiment scripts, chronological notebooks
and raw records have been removed from the active tree. They remain recoverable
from Git history and the local external archive; they are not runtime dependencies.
Historical throughput measurements do not qualify the newly consolidated build.
