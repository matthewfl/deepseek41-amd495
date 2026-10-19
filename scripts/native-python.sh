#!/usr/bin/env bash
set -euo pipefail
runtime_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export LD_LIBRARY_PATH="$runtime_root/cache/dependencies/openmpi4/usr/lib:$runtime_root/cache/dependencies/rocm72/opt/rocm-7.2.0/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="$runtime_root/python${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONFAULTHANDLER="${PYTHONFAULTHANDLER:-1}"
runtime_python="${DS41_TORCH_PYTHON:-/home/llm-server/llm-lab/envs/vllm-qwen27/bin/python}"
case "${DS41_DEBUGGER:-gdb}" in
  gdb)
    export DS41_GDB_ATTACHED=1
    exec gdb --batch --return-child-result -iex 'set debuginfod enabled off' \
      -ex 'set pagination off' -ex 'set confirm off' \
      -ex 'set disable-randomization off' -ex 'set debuginfod enabled off' \
      -ex 'set print thread-events off' \
      -ex 'handle SIGPIPE nostop noprint pass' \
      -ex 'handle SIGALRM nostop noprint pass' \
      -ex 'handle SIGTERM nostop noprint pass' \
      -ex run -ex 'thread apply all bt 32' \
      --args "$runtime_python" "$@"
    ;;
  none)
    export DS41_GDB_ATTACHED=0
    exec "$runtime_python" "$@"
    ;;
  *)
    echo 'DS41_DEBUGGER must be gdb or none' >&2
    exit 2
    ;;
esac
