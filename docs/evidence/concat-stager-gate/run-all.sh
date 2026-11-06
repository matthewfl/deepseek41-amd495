set -eu
python3 /home/llm-server/.cache/ds41-runs/concat-stager-gate/provider/run.py
export LD_LIBRARY_PATH=/home/llm-server/ds41-benchmarks/prefill1000/four128k-ring-spans-marker-profile-v1/runtime:/home/llm-server/.cache/ds41-sdk-attach-7.14/lib:/opt/rocm/lib
export LUCE_HIP_NO_AUTO_UMA=1
for mode in off on; do
 if [ "$mode" = on ]; then export LD_PRELOAD=/home/llm-server/.cache/ds41-runs/concat-vector-control/libconcat-control.so DS41_CONCAT_VECTOR_COPY=1; fi
 gdb --batch --return-child-result -ex 'set pagination off' -ex 'set print thread-events off' -ex 'set auto-solib-add off' -ex run --args /home/llm-server/.cache/ds41-runs/concat-vector-control/check-concat-fallbacks > /home/llm-server/.cache/ds41-runs/concat-stager-gate/fallback-$mode.log 2>&1
 done
