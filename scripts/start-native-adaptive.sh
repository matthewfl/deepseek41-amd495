#!/usr/bin/env bash
# Manual experimental native idle-worker integration launch; not speed-qualified.
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
build="${DS41_ADAPTIVE_BUILD:-/home/llm-server/ds41-lucebox-serving/adaptive/build-adaptive-qualification}"
[[ -x "$build/luce_server" ]] || { echo "Build is not ready: $build/luce_server" >&2; exit 1; }
export DS41_PROFILE=bootstrap-combined
export DS41_ENGINE_BINARY="$build/luce_server"
export DS41_ENGINE_LIBRARY_DIR="$build/deps/llama.cpp/ggml/src"
# Prepend every library from this build; never silently pair the new executable
# with preserved-baseline libraries inherited from another launch environment.
export LD_LIBRARY_PATH="$DS41_ENGINE_LIBRARY_DIR:$DS41_ENGINE_LIBRARY_DIR/ggml-hip${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export LUCE_DS41_BASELINE_VMM=1
export LUCE_DS41_CAPTURE_SAMPLES=1
export LUCE_DS41_EXPERT_SIDECARS="${DS41_EXPERT_SIDECARS:-$root/cache/native-expert-sidecars}"
mkdir -p -- "$LUCE_DS41_EXPERT_SIDECARS"
exec "$root/scripts/start-lucebox-decode.sh" "$@"
