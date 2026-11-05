# Qualified output-A strided conversion candidate

Private backend compiles and links against the current paired main objects. Numerical/API/timing qualification is separate and pending the independent actual-GGML fixture; this receipt is not a performance or serving claim.

Only local-device, unsplit, contiguous MXFP8[4096,1024,8,1] weights with noncontiguous F32[4096,2048,8,1] input strides[4,131072,16384] and the cuBLAS callback take the new path. The existing noncontiguous converter reads each original group directly into one BF16 matrix; a call-local descriptor communicates the already-rounded matrix to the unchanged callback interface. The graph tensor and other backends/shapes are unchanged. BF16 conversion uses the same `ggml_cuda_cast` rounding as the old contiguous converter; weight decode, F32 GEMM accumulation and output boundary remain unchanged.

Execution scratch changes from32MiB F32 outer packing plus16MiB nested BF16 activation to one16MiB BF16 outer matrix. The old conservative planner bound remains: no admission credit. Per-group logical activation traffic changes112→48MiB, saving512MiB across8groups. The existing NC converter is scalar while the contiguous converter is vectorized, so the actual paired fixture must decide the net latency benefit.

Rebuild uses the recorded compile command, then the current `ninja -t commands .../libggml-hip.so.0.9.11` link command with only ggml-cuda.cu.o replaced. The private artifact directory and SHA256 hashes are in compile.json. No main artifacts were modified and no model was loaded.
