Four-stream FFN synthetic screen, 2026-11-04

Base: 65ec8b6; GPU: gfx1151. No model weights or production dispatch changes.
The maintained screens now support DS41_SCREEN_Q=4; IQ2 WMMA and payload-floor
screens have enough independently owned experts, activation rows and scratch.

Build each NAME in gufo_iq2_rowgroup compact_scalar iq2_wmma ffn_payload_floor:

```sh
hipcc -O3 -UNDEBUG -DGGML_USE_HIP --offload-arch=gfx1151 -std=c++20 \
  -Iruntime/deps/llama.cpp/ggml/src -Iruntime/deps/llama.cpp/ggml/include \
  tests/runtime/screen_NAME.cu -o ~/.cache/ds41-runs/four-stream-NAME
flock -w 120 ~/.cache/ds41-gpu.lock timeout 60s env DS41_SCREEN_Q=4 \
  ~/.cache/ds41-runs/four-stream-NAME > NAME.csv 2> NAME.log
```

All four commands exited zero. Raw results, numerical assertions and source/binary
SHA256 hashes are alongside this file. `summary.json` reports medians across
three trials (nine for payload floor). Trials alternate reference/candidate
execution order with five timed repetitions; each route has independently owned
weights, rotating expert sets, and total allocation exceeds L2.

Final run compact speed ratios: Gufo row grouping 0.733x, scalar 0.943x,
IQ2 WMMA 0.115x. Mixed ~6% native: Gufo 0.755x, scalar 0.944x. Gufo and WMMA
pass NMSE <1e-6; scalar is bitwise equal; all screens verify finite outputs and
exact payload checksums. The Gufo screen also bounds maximum absolute error and
checks native outputs bitwise. These alternatives do not justify production use.

Payload checksum load is an optimistic bandwidth floor, not an FFN replacement.
Final compact pipeline 1.405ms vs raw load 1.138ms (1.235x ratio); mixed pipeline
1.641ms vs load 1.180ms (1.391x). Effective payload rates are 170 and 154GB/s.
An immediately preceding run gave compact 1.306/1.130ms and mixed 1.522/1.170ms;
absolute rates drift, but neither run supports a 2x FFN opportunity.

Budget projection (not a full-model profile): four tokens x six routes move
238.879MB compact payload per layer, roughly 257MB with native routes. At 40
target layers (the three next-token draft layers are excluded), the final synthetic
FFN gives ~56ms compact/~66ms mixed; raw loads alone cost ~46/~47ms. Actual reported continued four-stream decode is ~390ms/batch
(10.264 aggregate tokens/s). Subtracting synthetic ~61ms gives ~329ms unassigned;
this residual is an estimate, not measured attribution. Even replacing FFN with
its raw load floor saves only ~14ms, insufficient to reach the target100ms/batch
(40 aggregate tokens/s). That target requires roughly96-103GB/s of expert
payload alone, leaving about53ms for the rest after the raw FFN floor.

The existing full-layer fixture stager_cone_fixture.h is a multi-layer prefill
correctness fixture, not a ready production-size q4 decode benchmark. No new
full-layer fixture or model run was added; other agents are measuring dense and
attention paths. Expert overlap in live workloads can reduce memory traffic;
these independent-payload synthetic numbers are not full-model timing claims.

Each q4 trial uses 24 distinct expert IDs: `(trial*19+i)%30` for i=0..23.
There is no within-batch expert sharing in these measurements.

Dense projection follow-up (headers/source only, no GPU)

`dense-metadata-audit.json` records the actual prepared GGUF used by the current
four-by-131072 run, avoiding the obsolete Q8 bootstrap file. Every target layer's
q_a/q_b/kv/output_a/output_b and shared FFN matrices is MXFP8. HC projections are
F32 [20480,24]; routing is BF16 [5120,384]. Most other BF16 matrices are compressor
or indexer projections. All MXFP8 nonexpert matrices total ~7.05GB, excluding
Engram I8 embeddings. Reading those once at200GB/s already costs~35ms/batch;
this is an optimistic traffic floor, not a measured runtime.

No dtype dispatch cliff explains a50-80ms gap between q2 andq4. In
`deepseek4_graph.cpp` the paged execution scope sets `mmvq_batch_invariant` from
`w.hc_staggered_pre`, which V4.1 loader sets true. `mmvf.cu` admits F32/F16/BF16
products through eight columns under that flag, bypassing BF16's ordinary
three-column limit. MXFP8 has a dedicated scalar F32-activation/F32-accumulation
matvec through eight columns; q4's block unroll is already tuned to one.

`f16-lt.cuh` requires native F16 weights, F16 activation, F32 precision/output,
and at least512 columns. Thus GGML_CUDA_F16_LT_ALGO_INDEX=4 is a prefill/large
Engram optimization, not an accelerator for these four-row target products.
`bench/vendor_dense_probe.cpp` can tune rocBLAS BF16 algorithms with CPU sampled
references, but tests BF16-rounded activations/results and does not reproduce
this decode path. A new projection benchmark was not justified by a missing
structural dispatch. Kernel profiling should first establish whether MXFP8 F32
FMA/decode math or attention dominates the remaining~100ms GPU time.
