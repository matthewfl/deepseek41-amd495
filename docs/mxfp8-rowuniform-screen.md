# MXFP8 wave-uniform row screen: rejected

On gfx1151, forcing the existing 32-thread row identity through AMD readfirstlane changes q2 VGPR78→72 and SGPR40→44, and q3 VGPR95→89 and SGPR40→46. Neither kernel spills. The device code object uses wave32; this transformation is unsafe for a wave64 kernel containing two distinct logical rows.

The standalone source copies the current native MXFP8 kernel arithmetic and changes only row scalarization. It tests q2/q3 Q_A (5120×1280), KV (5120×512), Q_B (1280×32768), grouped O_A (eight 4096×1024 matrices, interleaved input), and O_B (8192×5120). Random finite physical MXFP8 block payloads and arbitrary F32 activations are shared between both variants. All output bytes match. This is an equivalence screen against the maintained kernel, not an independent mathematical accuracy or real-hidden-state study.

Each reported median uses 31 rotated paired measurements after four warm iterations. Pressure runs first touch 128 MiB on the same stream; that touch is excluded from events. This is an explicit cache-pressure proxy, not proof of a fully cold model execution. Weight/input layouts, FMA order, reductions and unroll schedules are unchanged.

Across one instance of each five shapes ×40 layers, pressure medians save only 0.043 ms at q2 and 0.019 ms at q3. Hot medians regress roughly 0.20 ms at q2 and save roughly 0.42 ms at q3. This is not a useful one-millisecond whole-round lever, despite the reduced register count. No production patch or full-model trial is warranted.

Raw paired medians are in `evidence/mxfp8-rowuniform.jsonl`. Actual artifacts are under `~/.cache/ds41-runs/mxfp8-rowuniform-v1/`; `kernels.s` provides compiler resource metadata. Build and run exclusively under the shared flock:

```sh
flock ~/.cache/ds41-gpu.lock sh -c '
/opt/rocm/bin/hipcc -O3 -UNDEBUG --offload-arch=gfx1151 \
 -DGGML_USE_HIP -DGGML_USE_CUDA -Iruntime/hip_compat \
 -Iruntime/deps/llama.cpp/ggml/include -Iruntime/deps/llama.cpp/ggml/src \
 -Iruntime/deps/llama.cpp/ggml/src/ggml-cuda \
 bench/mxfp8_rowuniform.hip.cpp -o /tmp/mxfp8-rowuniform && /tmp/mxfp8-rowuniform'
```

Add `--cuda-device-only -S` in place of the executable output/run for ISA inspection. No persistent shadow weights, model loads, precision changes, or runtime flags are introduced.
