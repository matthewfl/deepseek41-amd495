#!/usr/bin/env bash
# Opt-in native GPU/HTTP regression. Requires an otherwise idle running server.
# Exercises fresh, cache-sharing, and idle-to-active transitions in that order.
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"
output="${1:?Usage: scripts/check-agent-prefill.sh NEW_OUTPUT_DIRECTORY}"
if [[ -e "$output" ]]; then
    printf 'Output directory already exists: %s\n' "$output" >&2
    exit 2
fi
mkdir -p "$output"
python3 tools/qualify_agent_prefill.py --prompt-tokens 6144 26624 --output "$output/fresh.json"
python3 tools/qualify_native_cache.py shared-prefix --output-tokens 32 --deadline 180 --output "$output/cache-sharing.json"
# Allow ordinary idle maintenance and workspace shrinking before reactivation.
sleep 3
python3 tools/qualify_agent_prefill.py --output "$output/after-idle.json"
printf 'PASS concurrent Responses thinking, prefill progress, cache sharing and idle reactivation\n'
