#!/usr/bin/env bash
# Manual foreground launch of experimental 64K configurations.
# Historical source flags: preserved fast64k launcher; first bootstrap 64K decode pass recorded.
# No service/autostart. Ctrl-C stops the foreground server.
set -euo pipefail
# Exclude superseded experiment overrides from the qualified configuration.
unset LUCE_DS41_ENGRAM_READ_AHEAD_BANDS LUCE_DS41_WEIGHT_HEADROOM_MB
unset LUCE_DS4_DISABLE_GROUPED_OUTPUT_PROJECTION LUCE_MIX_WMMA_LDS_SWIZZLE
unset LUCE_DS41_MERGE_SMALL_TAIL
LAB="${DS41_LAB_ROOT:-/home/llm-server/llm-lab}"
profile="${DS41_PROFILE:-bootstrap-mixed}"
case "$profile" in
  bootstrap-mixed)
    default_engine=/home/llm-server/ds41-lucebox-decode/adaptive/build-mixed/luce_server
    default_model="$LAB/models/DeepSeek-V4.1-Flash-1017-IQ2-Q2-bootstrap.gguf"
    export LUCE_DS41_ADAPTIVE_MIXED_FFN=1
    unset LUCE_DS41_ADAPTIVE_DECODE LUCE_DS41_NATIVE_HOT_INDEX
    unset GGML_CUDA_MMB_DS41_Q2K_DOWN ;;
  bootstrap-adaptive|bootstrap-prefetch|bootstrap-combined)
    default_q2_mmb=0
    default_engine=/home/llm-server/ds41-lucebox-decode/adaptive/build-policy-a82a6164f9/luce_server
    if [[ "$profile" == bootstrap-prefetch ]]; then
      default_engine=/home/llm-server/ds41-lucebox-ffn/adaptive/build-prefill-64899d5e70/luce_server
      library_dir="${DS41_ENGINE_LIBRARY_DIR:-/home/llm-server/ds41-lucebox-ffn/adaptive/build-prefill-64899d5e70/lib}"
      [[ -d "$library_dir" ]] || { echo "Missing immutable library directory: $library_dir" >&2; exit 1; }
      export LD_LIBRARY_PATH="$library_dir${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
      export GGML_CUDA_MMB_DS41_IQ2_UP=1
      default_q2_mmb=1
    fi
    if [[ "$profile" == bootstrap-combined ]]; then
      default_q2_mmb=1
      export GGML_CUDA_MMB_DS41_IQ2_UP=1
      default_engine=/home/llm-server/ds41-lucebox-combined/adaptive/build-combined-693305c6c6/luce_server
      library_dir="${DS41_ENGINE_LIBRARY_DIR:-/home/llm-server/ds41-lucebox-combined/adaptive/build-combined-693305c6c6/lib}"
      [[ -d "$library_dir" ]] || { echo "Missing immutable library directory: $library_dir" >&2; exit 1; }
      export LD_LIBRARY_PATH="$library_dir${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
      export LUCE_DS41_HC_PRE_BORROW_INPUT=1
      export LUCE_DS41_HC_POST_BORROW_BOUNDARY=1
      export GGML_CUDA_MMB_DS41_IQ2_PAIRED=1
    fi
    default_model="$LAB/models/DeepSeek-V4.1-Flash-1017-IQ2-Q2-bootstrap.gguf"
    export LUCE_DS41_ADAPTIVE_MIXED_FFN=1
    unset LUCE_DS41_ADAPTIVE_DECODE
    export LUCE_DS41_NATIVE_HOT_INDEX="${DS41_NATIVE_HOT_INDEX:-/home/llm-server/ds41-adaptive-runtime/cache/official-fp4-hot-index.json}"
    export LUCE_DS41_NATIVE_HOT_MIB="${DS41_NATIVE_HOT_MIB:-256}"
    export GGML_CUDA_MMB_DS41_Q2K_DOWN="${DS41_PREFILL_Q2_MMB:-$default_q2_mmb}"
    [[ -f "$LUCE_DS41_NATIVE_HOT_INDEX" ]] || {
      echo 'Missing native source index; see docs/OFFICIAL_FP4_HOT_INDEX.md' >&2
      exit 1
    } ;;
  reference107)
    default_engine=/home/llm-server/ds41-lucebox-decode/adaptive/build-mixed/luce_server
    default_model="$LAB/models/Lucebox-DeepSeek-V4.1-Flash-1017-ROCMFP-GGUF/DeepSeek-V4.1-Flash-1017-ROCMFP2S-IM1017.gguf"
    export LUCE_DS41_ADAPTIVE_DECODE=1
    unset LUCE_DS41_ADAPTIVE_MIXED_FFN LUCE_DS41_NATIVE_HOT_INDEX
    unset GGML_CUDA_MMB_DS41_Q2K_DOWN ;;
  *) echo 'DS41_PROFILE must be bootstrap-mixed, bootstrap-adaptive, bootstrap-prefetch, bootstrap-combined or reference107' >&2; exit 2 ;;
esac
if [[ -n "${DS41_ENGINE_LIBRARY_DIR:-}" ]]; then
  [[ -d "$DS41_ENGINE_LIBRARY_DIR" ]] || { echo "Missing immutable library directory: $DS41_ENGINE_LIBRARY_DIR" >&2; exit 1; }
  engine_library_path="${LD_LIBRARY_PATH:-}"
  if [[ "${engine_library_path%%:*}" != "$DS41_ENGINE_LIBRARY_DIR" ]]; then
    export LD_LIBRARY_PATH="$DS41_ENGINE_LIBRARY_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  fi
fi
ENGINE="${DS41_ENGINE_BINARY:-$default_engine}"
[[ -x "$ENGINE" ]] || { echo "Missing adaptive engine: $ENGINE" >&2; exit 1; }
export DS41_MODEL="${DS41_MODEL:-$default_model}"
export DS41_ALLOCATION=direct
unset GGML_CUDA_ENABLE_UNIFIED_MEMORY
export DS41_CHUNK="${DS41_CHUNK:-8192}"
export DS41_CONTEXT="${DS41_CONTEXT:-73728}"
session_slots="${DS41_PREFIX_CACHE_SLOTS:-0}"
[[ "$session_slots" =~ ^([0-9]|[1-5][0-9]|6[0-4])$ ]] || { echo 'DS41_PREFIX_CACHE_SLOTS must be 0..64' >&2; exit 2; }
session_args=(--prefix-cache-slots "$session_slots" --disk-prefix-cache off)
if (( session_slots > 0 )); then
  [[ -n "${DS41_ENGINE_BINARY:-}" && -n "${DS41_ENGINE_LIBRARY_DIR:-}" ]] || {
    echo 'Session slots require an explicit current adaptive-serving binary and matching DS41_ENGINE_LIBRARY_DIR' >&2; exit 2;
  }
  [[ "${LUCE_DS41_SESSION_SNAPSHOT_MIB:-}" =~ ^[1-9][0-9]*$ ]] || {
    echo 'Set an explicit LUCE_DS41_SESSION_SNAPSHOT_MIB budget when enabling session slots' >&2; exit 2;
  }
  export LUCE_DS41_LIVE_SESSION_CACHE="${LUCE_DS41_LIVE_SESSION_CACHE:-1}"
  session_args+=(--prefix-cache-max-mib "$LUCE_DS41_SESSION_SNAPSHOT_MIB" --prefill-cache-slots 0 --agent-turn-cache)
fi
export GGML_CUDA_DS4_HC_POST_VEC4=1
export GGML_CUDA_F16_LT=1
export GGML_CUDA_F16_LT_ALGO_INDEX=4
export GGML_CUDA_MLA_DENSE_HIGH_RATIO=1
export GGML_CUDA_MLA_DENSE_WMMA=1
export GGML_CUDA_MLA_STREAM_WMMA=1
export GGML_CUDA_MLA_STREAM_WMMA_HEAD_GROUPS=2
export GGML_CUDA_MLA_STREAM_WMMA_WAVES=16
export GGML_CUDA_MMB_DENSE_Q8=1
export GGML_CUDA_MMB_F32_SPLIT=1
export GGML_CUDA_MMQ_MOE_X=64
export GGML_CUDA_SPILL_BUFFER_MB=4096
export LUCE_DS41_CAUSAL_DECODER_TAIL=1
export LUCE_DS41_DECODE_CACHE_STATS=1
export LUCE_DS41_DECODE_REUSE_ARENA=1
export LUCE_DS41_DECODE_STABLE_F16=1
export LUCE_DS41_DEVICE_ONLY_BOUNDARY=1
export LUCE_DS41_DEVICE_ONLY_PREFILL=1
export LUCE_DS41_ENGRAM_CHUNK=2048
export LUCE_DS41_ENGRAM_DECODE_READERS=8
export LUCE_DS41_ENGRAM_F16_LT=1
export LUCE_DS41_ENGRAM_NO_PREFETCH=1
export LUCE_DS41_ENGRAM_PREFILL_READERS=16
export LUCE_DS41_ENGRAM_SPLIT_BF16=1
export LUCE_DS41_ENGRAM_TRACE_IO=1
export LUCE_DS41_ENGRAM_URING=1
export LUCE_DS41_HC_POST_INPLACE=1
export LUCE_DS41_INDEXER_F32_PREC=1
export LUCE_DS41_KV_ONLY_SOURCE_PREFIX=1
export LUCE_DS41_MMAP_CPU_EMBEDDINGS=1
export LUCE_DS41_MONOLITHIC_HOST_SPILL=1
export LUCE_DS41_MONOLITHIC_LAYER_MAJOR=1
export LUCE_DS41_MONOLITHIC_MULTI_BAND=1
export LUCE_DS41_MONOLITHIC_PREFILL_FLASH=1
export LUCE_DS41_MONOLITHIC_PREFILL_GPU_HC=1
export LUCE_DS41_PREFILL_ARENA_HANDOFF=1
export LUCE_DS41_PREFILL_SHARED_ARENA=1
export LUCE_DS41_RELEASE_ENGRAM_KEYS=1
export LUCE_DS41_RELEASE_PROMPT_EMBEDDINGS=1
export LUCE_DS41_VERIFY_GRAPH_DECODE=1
export LUCE_DS4_DECODE_ATTN_CACHE_MB=10240
export LUCE_DS4_DIRECT_CONTIGUOUS_CAUSAL=1
export LUCE_DS4_ENGRAM_DEVICE=1
export LUCE_DS4_FUSED_VERIFY=1
export LUCE_DS4_FUSE_COLLAPSE=1
export LUCE_DS4_LAYER_MAJOR_DEVICE_RESIDUAL=1
export LUCE_DS4_PREFILL_ARENA_CHUNK_MB=0
export LUCE_DS4_PREFILL_F16_KV_ALL=1
export LUCE_DS4_RECLAIM_PREFILL_FFN=1
export LUCE_DS4_TIMING=1
export LUCE_HIP_NO_AUTO_UMA=1
export LUCE_MIX_WMMA_BN=128
export LUCE_ROCMFP2_WMMA_PREFILL=1
export OMP_NUM_THREADS=32
export LUCE_CPU_EMBED_THREADS=8
export LUCE_DS41_LAYER_SCOPED_ENGRAM_KEYS=1
export LUCE_DS41_ENGRAM_RELEASE_ARENA=0
# Whole-server shared lock; inference and other GPU fixtures cannot overlap.
exec 9>"$LAB/run/suite.lock"
flock -n 9 || { echo 'Another GPU test holds suite.lock' >&2; exit 1; }
[[ -f "$DS41_MODEL" ]] || { echo "Missing model: $DS41_MODEL" >&2; exit 1; }
# All profiles are experimental compact checkpoints; none is quality-approved.
# Adaptive profiles enable native hot promotion. With DS41_DEBUGGER=none:
# bootstrap-combined measured11.77–11.93decode/513.51–520.29prefillTPS at64K.
# bootstrap-prefetch measured11.765decode/484.56prefillTPS at64K.
# bootstrap-adaptive withDS41_PREFILL_Q2_MMB=1 measured11.668/445.82TPS.
# No profile claims native-checkpoint quality equivalence.
args=("$ENGINE" "$DS41_MODEL" --host 127.0.0.1 --port "${DS41_PORT:-8142}"
      --target-device hip:0 --max-ctx "$DS41_CONTEXT" --ds4-prefill dense
      --chunk "$DS41_CHUNK" "${session_args[@]}" "$@")
case "${DS41_DEBUGGER:-gdb}" in
  gdb) exec gdb --batch --return-child-result -iex 'set debuginfod enabled off' \
      -iex 'set auto-solib-add off' \
      -ex 'set pagination off' -ex 'set print thread-events off' \
      -ex 'set disable-randomization off' -ex 'handle SIGPIPE nostop noprint pass' \
      -ex 'handle SIGTERM nostop noprint pass' -ex run \
      -ex 'python if gdb.selected_inferior().pid: print("[ds41-gdb] loading shared-library symbols after abnormal stop"); gdb.execute("sharedlibrary"); gdb.execute("thread apply all bt 32")' \
      --args "${args[@]}" ;;
  none) exec "${args[@]}" ;;
  *) echo 'DS41_DEBUGGER must be gdb or none' >&2; exit 2 ;;
esac
