#!/usr/bin/env bash
set -euo pipefail
runtime_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
exec "$runtime_root/scripts/native-python.sh" "$runtime_root/tools/serve.py" "$@"
