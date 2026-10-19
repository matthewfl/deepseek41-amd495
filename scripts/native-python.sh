#!/usr/bin/env bash
set -euo pipefail
runtime_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export LD_LIBRARY_PATH="$runtime_root/cache/dependencies/openmpi4/usr/lib:$runtime_root/cache/dependencies/rocm72/opt/rocm-7.2.0/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="$runtime_root/python${PYTHONPATH:+:$PYTHONPATH}"
exec "${DS41_TORCH_PYTHON:-/home/llm-server/llm-lab/envs/vllm-qwen27/bin/python}" "$@"
