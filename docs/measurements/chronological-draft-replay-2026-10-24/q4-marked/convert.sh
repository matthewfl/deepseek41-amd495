#!/bin/bash
set -euo pipefail
flock /home/llm-server/.cache/ds41-gpu.lock timeout 120 /home/llm-server/ds41-adaptive-runtime/build/server/ds41-requant-draft /home/llm-server/ds41-adaptive-runtime/state/prepared/e5dfeb3dfd5d252fd28da07ca39023f6f27dd1baf8a9d6a7c70f72e80ad8b22e/ds41-mtp-native-v1/model.gguf /home/llm-server/.cache/ds41-runs/mtp-chronological-q4-marked-v1/model.gguf 32 q4_k > /home/llm-server/.cache/ds41-runs/mtp-chronological-q4-marked-v1/conversion.jsonl 2> /home/llm-server/.cache/ds41-runs/mtp-chronological-q4-marked-v1/conversion.stderr
