# Setup

Run commands from the repository root. The qualified platform is Linux x86-64 and AMD gfx1151, using a 192 GB unified-memory machine. The internal backend name is AMD495.

## Hardware and storage

Qualification used 32 CPU threads, 73,728-token context capacity, 8,192-token prefill chunks and two configured slots. Use fast local storage for preparation and Engram reads.

The tested source has about 510 GB of safetensors; prepared target and draft add roughly 375 GB. Allow around 0.9 TB retained storage before download caches, interrupted files and working headroom. At least 1.2 TB free is a planning recommendation, not an enforced minimum. Keep the official source: native expert overlays and provenance checks use it after preparation.

RAM admission depends on context, workspace and Linux pressure. Virtual address space and `VmLck` are not physical available memory. Published rates apply to the measured 192 GB machine.

## Dependencies

Tested software includes Arch Linux, ROCm 7.2.4, CMake, Ninja, a C++20 compiler and Python 3.12+ for the pinned preparation dependencies. Native dependencies include HIP, rocBLAS, hipBLAS, hipBLASLt, SQLite3, OpenSSL Crypto, liburing and libjpeg-turbo development headers. PNG decoding is vendored at a pinned revision.

On Arch Linux:

```sh
sudo pacman -S --needed base-devel cmake ninja python python-pip \
  rocm-hip-sdk hipblas hipblaslt rocblas sqlite openssl liburing libjpeg-turbo
export PATH="/opt/rocm/bin:$PATH"
export CMAKE_PREFIX_PATH="/opt/rocm"
python3 -m venv .venv
.venv/bin/pip install -r tools/preparation-requirements.txt
```

Other distributions need corresponding development packages and ROCm support for gfx1151; they have not been qualified by this result. Confirm user access to `/dev/kfd` and the render device, and that `rocminfo` reports gfx1151. Preparation dependencies are pinned in the repository.

On systems using the usual device groups, an administrator can grant access with
`sudo usermod -aG video,render "$USER"`. Start a new login session afterward and
check `id -nG` and `ls -l /dev/kfd /dev/dri/renderD*`. Group names and device
permissions are distribution policy; ordinary serving runs as a limited user.

## Memory locking

The dedicated server requires **unlimited RLIMIT_MEMLOCK** before model initialization. Linux on-fault locking pins ordinary pages as used. Fresh read-only source mappings are excluded before reading so source-file cache stays reclaimable; model owners release pinned allocations during retirement.

```sh
ulimit -l
```

It must report `unlimited`. Use `ulimit -l unlimited` if the hard limit permits it. Otherwise an administrator must configure a per-user limit and you must start a fresh login session. A typical PAM configuration in `/etc/security/limits.d/ds41.conf` is:

```text
your-user soft memlock unlimited
your-user hard memlock unlimited
```

Replace `your-user`. Service managers have separate limits; the optional [user service](systemd.md) sets unlimited memlock explicitly. Do not run inference as root to bypass this requirement. Startup fails clearly when process pinning is unavailable.

## Official checkpoint

Use [deepseek-ai/DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017), the official safetensors repository. A third-party GGUF is not the documented first-start input.

The official [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli) provides one download method:

```sh
.venv/bin/pip install huggingface_hub
.venv/bin/hf download deepseek-ai/DeepSeek-V4.1-Flash-1017 \
  --local-dir models/DeepSeek-V4.1-Flash-1017
```

This is a large transfer. Use `--revision` with a repository commit for an immutable download. Retain `config.json`, `tokenizer.json`, `model.safetensors.index.json` and every indexed shard, including draft tensors. Keep files from the same revision.

Public files do not require embedding a token in this project's configuration. If authentication is needed, use `hf auth login` or the CLI's `HF_TOKEN` mechanism; private/gated access requires authorization. Follow the model license. No download token is sent to the inference server.

## Build and configure

```sh
scripts/check.sh
scripts/build.sh
cp config/example.toml config/local.toml
```

CPU checks build in `build/cpu`. The native build produces `build/server/ds41-server` and `ds41-checkpoint-converter` with at most 32 jobs. Building downloads no model and runs no GPU fixtures.

Qualified manual configuration:

```toml
[model]
checkpoint = "../models/DeepSeek-V4.1-Flash-1017"
prepared_model = ""
hot_index = ""
mtp = true
speculation_min_probability_ratio = 1.0
vocab_lookup = "binary"
indexer_lookup = "exact"
indexer_candidates = 16384

[server]
host = "127.0.0.1"
port = 8142
context = 73728
chunk = 8192
threads = 32
concurrency = 2

[adaptive]
state = "../state"
```

Paths resolve relative to the TOML file. Empty prepared paths select server-owned preparation. The launcher sanitizes inherited private tuning variables and applies the supported profile.

```sh
scripts/serve.sh --check
scripts/serve.sh
```

Preparation validates source identity, builds compact target/native draft artifacts and an expert source catalog, and atomically publishes manifests. Compatible completed preparation is reused. Conversion and loading take substantial time. Do not edit source shards during preparation or serving. `--check` loads no model and does not prove sufficient memory.

The HTTP endpoint defaults to loopback port 8142. Stop with Ctrl-C; no autostart is installed.

## Optional GPU validation

```sh
cmake -S . -B build/server -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DDS41_BUILD_SERVER=ON -DDS41_BUILD_GPU_TESTS=ON
cmake --build build/server --target ds41-gpu-tests -j32
ctest --test-dir build/server -L gpu --output-on-failure
```

Do not rebuild shared libraries while serving. The launcher and GPU runner share an exclusive lock; a busy-lock skip is not a passing test. See [benchmarks](benchmarks.md).
