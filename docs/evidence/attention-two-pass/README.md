# Three-pass D512 WMMA attention: rejected diagnostic

Bench-only checkpoint700aef9; no production dispatch changes. The complete
QK / softmax / PV pipeline is slower than the qualified padded streaming
kernel on gfx1151. No integration or serving throughput claim is justified.

| Queries | Compressed history | Pipeline ms | Padded ms | Speedup |
|---:|---:|---:|---:|---:|
|512|65536|18.478264|10.689782|0.5785|
|512|131072|19.157593|11.337794|0.5918|
|2048|65536|73.126480|42.633780|0.5830|
|2048|131072|75.683755|44.967180|0.5941|

Each query sees128 raw and512 independently selected, sorted compressed rows,
64 heads, D512. F32 Q, F16 KV, F32 outputs; forward/inverse RoPE enabled for
timing, with sink-dominated heads included. Six alternating paired timings;
64MiB eviction kernel precedes each interval and is excluded. The candidate
interval includes all three kernels and their intermediate traffic. Allocation,
host setup, copies, and reference calculations are excluded for both paths.

The candidate uses four-wave full-D QK (one CTA/query/keytile), global stable
softmax including the sink, and one16-wave all64-head PV CTA/query. It removes
cross-wave score reduction and online rescaling but rereads Q per keytile,
materializes scores/probabilities, and reloads KV for PV. These tradeoffs were
not profitable. Per-pass timing/counters have not yet isolated the cause.

Scratch is exactly125,960,192B at512 or503,840,768B at2048: F32[Q,64,640]
scores + F16[Q,64,640] unnormalized exponentials + F32[Q,64] denominator.
No dense global KV gather/packing is used. These diagnostic hipMalloc owners
are not production bank admission proof.

Numerical checks compare every output for finiteness and report candidate vs
padded NMSE/maxabs;32 deterministic sampled coordinates also use independent
FP64 dot/softmax/PV reference (with input Q rounded at the maintained F16 WMMA
boundary). Full-window candidate-vs-padded NMSE is3.70e-8–3.82e-8. Sampled FP64
NMSE is1.56e-8–3.35e-8, comparable to the padded baseline's1.55e-8–3.32e-8.
Empty/partial selected/raw windows and disabled RoPE also pass the diagnostic
numerical guard. This is not a model quality or bitwise equivalence claim:
full-D reduction and global softmax change summation and F16 rounding order.

Reproduce under the shared exclusive lock, with no model or concurrent build:

```sh
flock ~/.cache/ds41-gpu.lock python3 bench/run_screen_attention_two_pass.py \
  --build /home/llm-server/ds41-adaptive-runtime/build/server \
  --output /home/llm-server/.cache/ds41-runs/attention-two-pass-v1 --run
```

The runner extracts maintained WMMA/RoPE/padded-kernel source and instantiates
only these diagnostic kernels, avoiding a full backend rebuild. Recorded run
session66143 exited0; full compile warnings and results are in results.log.
