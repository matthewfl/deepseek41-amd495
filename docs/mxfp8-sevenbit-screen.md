# Exact seven-bit MXFP8 screen: rejected

A bounded actual-device follow-up tests a lossless representation rather than rejecting it solely from entropy estimates. The tensor-global dictionary holds127 original FP8 byte values; index127 escapes to the original byte. Each256-value block retains its8 scale bytes, uses224 packed-index bytes, and has a4-byte exception-stream checkpoint. Each warp lane decodes eight indices, prefix-scans lane escape counts using five shuffle steps, then reads its exceptions in original order. No per-value bitmap or lossy reconstruction is used.

The Q_B shape is K1280,N32768. Its synthetic full physical allocation repeats512 evenly spaced actual blocks from `blk.0.attn_q_b.weight`, retaining the measured code distribution and actual scale/payload bytes while reading only135168 model bytes. This is not a full-tensor histogram or real hidden-input test. Arbitrary F32 queries are shared by native and compressed kernels. All q2/q3 output bytes match the maintained native arithmetic/FMA order.

Total weight bytes including dictionary, offsets and exceptions fall43,253,760→39,273,087 (9.20%). With128MiB cache pressure before each launch,31 rotated measured pairs after four warm pairs give:

| Queries | Native ms | Seven-bit ms | Change |
|---|---:|---:|---:|
|2|0.339200|0.371360|+9.5%|
|3|0.339081|0.379760|+12.0%|

The pressure touch is outside event timing and is a proxy rather than proof of full-model cache state. Dictionary/exception resolution and index unpacking exceed the saved bandwidth. Reject this representation; no production integration or broader sweep is warranted. The exact-output oracle is equivalence to the maintained kernel, not an independent mathematical-accuracy claim.

Artifacts are `~/.cache/ds41-runs/mxfp8-sevenbit-v1/`, with medians copied to `evidence/mxfp8-sevenbit.jsonl`. Reproduce sample extraction with gguf-py on PYTHONPATH:

```sh
PYTHONPATH=runtime/deps/llama.cpp/gguf-py python bench/mxfp8_sevenbit_sample.py MODEL.gguf /tmp/mxfp8-sample.bin
flock ~/.cache/ds41-gpu.lock sh -c '
/opt/rocm/bin/hipcc -O3 -UNDEBUG --offload-arch=gfx1151 \
 -DGGML_USE_HIP -DGGML_USE_CUDA -Iruntime/hip_compat \
 -Iruntime/deps/llama.cpp/ggml/include -Iruntime/deps/llama.cpp/ggml/src \
 -Iruntime/deps/llama.cpp/ggml/src/ggml-cuda \
 bench/mxfp8_sevenbit.hip.cpp -o /tmp/mxfp8-sevenbit && /tmp/mxfp8-sevenbit /tmp/mxfp8-sample.bin'
```
