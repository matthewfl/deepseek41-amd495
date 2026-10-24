#!/usr/bin/env bash
# Diagnostic only. Root must approve the marked artifact and completed build.
set -euo pipefail
root=/home/llm-server/ds41-adaptive-runtime
capture=/home/llm-server/.cache/ds41-runs/decode17-q3-seed-block2-confidence-capture-v1
native="$root/state/prepared/e5dfeb3dfd5d252fd28da07ca39023f6f27dd1baf8a9d6a7c70f72e80ad8b22e/ds41-mtp-native-v1/model.gguf"
q8="/home/llm-server/.cache/ds41-runs/mtp-chronological-q4-marked-v1/model.gguf"
out="/home/llm-server/.cache/ds41-runs/mtp-chronological-q4-marked-v1"
head=/home/llm-server/llm-lab/cache/hnsw-vocab/capture-v1/head5120.bf16
lock=/home/llm-server/.cache/ds41-gpu.lock
test -f "$q8"
test -d "$out"

export LUCE_DS41_DSPARK_REFERENCE_LINEAR=1
export LUCE_DS41_DSPARK_REFERENCE_QAT=0
export LUCE_DS41_DSPARK_INPUT_RMS=0
export LUCE_DS41_MTP_HOST_MAPPED=1
export LUCE_DS4_DRAFT_SWAP=0
export LUCE_HIP_NO_AUTO_UMA=1
export OMP_NUM_THREADS=32
# Four independent artifact/phase owners; each repeats the complete phase.
flock "$lock" timeout 120 "$root/build/server/ds41-replay-draft" "$capture/drafts/cold/manifest.json" "$out/q4-cold" --chronological --passes 3 --draft "$q8" >"$out/q4-cold.stdout" 2>"$out/q4-cold.stderr"
flock "$lock" timeout 120 "$root/build/server/ds41-replay-draft" "$capture/drafts/continued/manifest.json" "$out/q4-continued" --chronological --passes 3 --draft "$q8" >"$out/q4-continued.stdout" 2>"$out/q4-continued.stderr"
# Head replay reads generated hidden, but emits original source capture IDs.
flock "$lock" timeout 60 "$root/build/server/ds41-bench-draft-vocab" "$head" "$q8" --stream-batch "$out/q4-cold/manifest.json" 1024 >"$out/q4-cold-head.jsonl" 2>"$out/q4-cold-head.stderr"
flock "$lock" timeout 60 "$root/build/server/ds41-bench-draft-vocab" "$head" "$q8" --stream-batch "$out/q4-continued/manifest.json" 1024 >"$out/q4-continued-head.jsonl" 2>"$out/q4-continued-head.stderr"
# Separate variant reports prevent duplicate same-mode cases from being pooled.
for variant in q4; do
  python "$root/bench/draft_head_phase_compare.py" \
    --screen /home/llm-server/.cache/ds41-runs/mtp-current-phase-screen.json \
    --replay "$out/$variant-cold-head.jsonl" "$out/$variant-continued-head.jsonl" \
    --allow-changed-chain --output "$out/$variant-original-target-bounds.json"
done
