set -eu
export LD_LIBRARY_PATH=/home/llm-server/ds41-benchmarks/prefill1000/four128k-prefetch-copies-marker-profile-v1/runtime:/home/llm-server/.cache/ds41-sdk-attach-7.14/lib:/opt/rocm/lib
export LUCE_HIP_NO_AUTO_UMA=1 GGML_CUDA_EAGER_REPLAY=0 LUCE_DS41_HIP_BLOCKING_WAIT=1
export LD_PRELOAD=/home/llm-server/.cache/ds41-runs/hc-f32-lt-current/libhc-f32-lt.so
gdb -q -batch --return-child-result -ex 'set pagination off' -ex 'set print thread-events off' -ex run -ex 'info sharedlibrary' --args /home/llm-server/.cache/ds41-runs/hc-f32-lt-current/check-hc-f32-lt /home/llm-server/.cache/ds41-runs/hc-f32-lt-current
