# Compact FFN per-wave row scalarization screen

Source/ISA audit found expert IDs and expert-table pointers already scalar (`s_load`). Per-wave row indices remained VGPR values (`v_lshr`, `v_lshl_add`, vector row-stride multiply) in compact IQ2 gate/up and Q2 four-row down. The isolated candidate copies the existing headers and applies readfirstlane only to row metadata. All integer products, floating accumulation, reduction order, codecs and activation contracts are unchanged.

The candidate is explicitly guarded by gfx1151 and `__builtin_amdgcn_wavefrontsize()==32`; other targets or wave64 retain the original row. A hardware wave64 contains two logical 32-lane output rows, so unguarded scalarization is unsafe there. The compiler exposes no wavefront-size preprocessor macro in this toolchain. Code-object metadata confirms the tested binaries use wave32.

| Kernel | VGPR original/candidate | SGPR original/candidate | LDS/private/spills |
|---|---:|---:|---|
| Compact IQ2 gate/up |77 /72|25 /30|0 /0 /0|
| Q2 four-row down |45 /41|26 /28|0 /0 /0|

The model-free screen uses official D5120/H2304/R6, independently encoded compact/native payloads larger than cache, rotating route IDs, and input32-block magnitudes varied by powers of two. It measures the entire existing FFN pipeline in the same executable with alternating candidate/baseline event order. Every output bit matches in all45 q1–5 × compact/mixed/allnative × three trials. Native controls bypass the changed compact math.

Two bounded screens completed normally. The first validated the row-only concept on an explicitly wave32 code object; the second validated the explicit target/wave guard. Raw data preserves both. The guarded medians are:

| q | Case | Original ms | Candidate ms |
|---|---|---:|---:|
|2|Compact|.730449|.724913|
|2|Mixed|.836409|.853865|
|2|Native control|1.493409|1.562609|
|3|Compact|1.107897|1.140137|
|3|Mixed|1.255449|1.197081|
|3|Native control|2.237674|2.315730|

These small/inconsistent changes, including native-control drift, establish **no robust full-pipeline improvement**. Register reduction alone is insufficient. Reject production integration and do not infer model TPS from the mixed-case positive sample.

Build and run held the shared GPU/build flock; no model/server, shared build mutation or hardware setting change:

```
/opt/rocm/bin/hipcc -O3 -UNDEBUG -DGGML_USE_HIP --offload-arch=gfx1151 -std=c++20 -Iruntime/deps/llama.cpp/ggml/src -Iruntime/deps/llama.cpp/ggml/include tests/runtime/screen_compact_scalar.cu -o /tmp/screen-compact-scalar-guarded
timeout 60s /tmp/screen-compact-scalar-guarded
```

Candidate headers are confined to `tests/runtime/compact_scalar_prototype/`; production is unchanged. Code-object resource summary and raw outputs are in `docs/evidence/compact-row-scalar/`.
