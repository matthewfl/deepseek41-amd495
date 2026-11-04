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

## Followup attribution and exact F16 Q prepack

One2048-query/131072-history followup separates the stages (three timed warm
invocations per stage, no eviction between stage invocations). This diagnostic
is distinct from the six paired whole-pipeline timings.

| Stage | Original ms | Prepacked Q ms |
|---|---:|---:|
| QK |50.189304|34.561813|
| Softmax |3.584120|3.570773|
| PV |20.919413|20.927761|
| Q pack |—|1.598360|
| Paired full pipeline |75.587941|61.363219|
| Paired padded reference |44.983048|44.911747|

The initial QK implementation rotated and converted each Q fragment from F32
to F16 forty times. Prepacking applies exactly the maintained F32 rotation and
F16 conversion once, stores the original head/token/dimension layout, and QK
reads those F16 fragments. The full pipeline includes this additional kernel.
It adds134,217,728B Q scratch at2048, for638,058,496B total (608.5MiB).
The repeated conversion was material: avoiding it reduces full-pipeline time
by18.8%, but the candidate remains36.6% slower than padded streaming.

Full-window and FP64 sampled numerical results are unchanged in the logs after
prepacking. This rules out a numerical benefit obtained by changing that
precision boundary in these tests. The result rejects this implementation,
not all possible separated QK/PV schedules. More specific attribution than the
stage timings requires resource/counter measurements; no claim that barriers
are irrelevant or that external bandwidth is the sole bottleneck is made.

Run the bounded prepacked case using the same wrapper under flock:

```sh
DS41_ATTENTION_ONE_CASE=1 DS41_ATTENTION_PACK_Q=1 \
  flock ~/.cache/ds41-gpu.lock python3 bench/run_screen_attention_two_pass.py \
  --build /home/llm-server/ds41-adaptive-runtime/build/server \
  --output /home/llm-server/.cache/ds41-runs/attention-two-pass-packed-v1 --run
```

Omit DS41_ATTENTION_PACK_Q for the original stage attribution. Sessions59857
and51360 both exited0 and released the shared lock. No model weights or
production admission/dispatch were changed.
