# Exact batched binary vocabulary scan proof

Standalone q2/q3 full129280-row packed binary matrix screen, gfx1151. Production quant_query and scan_dot copied unchanged; candidate keeps each query's int32 dot and final FP32 expression, sharing only packed weight loads. All score output bits match. Includes quantization in event timing;40 samples/mode, alternating order,128MiB pressure write before each measurement. Synthetic weights/queries; no target model and no full pipeline/rerank timing.

Results: q2 1.149289→.758381ms (saving .390907), q3 1.650826→.823516ms (saving .827311). Target graph currently builds single-lane ops, so graph grouping and graph-owned scratch pricing are still required before any production benefit. Markov draft depths remain sequential.

Reproduce under shared lock:

```sh
flock /home/llm-server/.cache/ds41-gpu.lock sh -c '/opt/rocm/bin/hipcc -O3 --offload-arch=gfx1151 tests/runtime/screen_vocab_batched_scan.hip.cpp -o /tmp/ds41-vocab-batch-screen && /tmp/ds41-vocab-batch-screen'
```

Default production path is unchanged by this proof. It does not establish whole-model speedup or quality beyond identical scan scores.
