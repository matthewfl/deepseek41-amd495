# Reject existing integer MMQ16 for24experts x3routes

One fixed existing-engine candidate; no production changes or tuning sweep.
The private fixture instantiates the existing IQ2_XXS and Q2_K integer-WMMA
MMQ engine at16columns, using its immutable independent-expert pointer hook.
GPU route grouping is the existing mm_ids helper. Gate/up projections run as
two existing MMQ calls; existing SwiGLU arithmetic joins them; existing MMQ
quantization/layout and Q2_K MMQ implement down; route contributions combine
in their original token order. Weights remain canonical compact payloads.

Topology: four independent streams with three tokens each; each stream has
six experts reused by its three tokens, with disjoint expert sets across
streams. Thus24experts each appear3times,72routes total. Each token has an
independent F32 input and its six routes share that input. Includes zero routing
weights. Seed14071, production5120x2304 geometry, separately allocated IQ2 gate,
IQ2 up and Q2 down for every expert;238.879MB unique compact payload.

Baseline is the actual current launch_batched_wide plus token combine, including
its compatibility native branch launches on compact-only payloads. Its every
route output is bitwise equal to independent production q1 launches. The
candidate is compact-only; native fallback is checked/timed separately without
claiming acceleration.

## Accepted result: reject

| pipeline | median ms |
|---|---:|
| Current full pipeline | 4.243920 |
| Existing integer MMQ16 full pipeline | 6.195960 |
| Current/MMQ16 speed ratio | 0.685x |

| component | current ms | MMQ16 ms |
|---|---:|---:|
| grouping | none | .007920 |
| input quantization | .017320 | .010680 |
| gate/up +activation | 2.092480 fused | 1.265080 +1.297880 +.009840 |
| hidden quantization | .018000 | .009400 |
| down | 1.707320 | 3.630800 |
| token combine | .016080 | .010840 |

Both major projection stages regress. Down is2.13x slower and gate/up are1.22x
slower before activation. Grouping/quantization overhead cannot explain or fix
this result. Component timings run separately with warm inputs; they are not
expected to sum exactly to alternating end-to-end timings. Current full total
also includes the compatibility native branch overhead.

HIP event medians: each timed sample uses five repetitions, then end-to-end
alternates baseline/candidate order over five rounds and reports median of
those samples. Includes grouping, quantization and combine. Independent CPU
oracle time1.524s is outside GPU timings.

## Numerical checks

All61440 final token output floats are finite and compared. Relative max error
below is maxabs divided by maximum absolute reference output, not elementwise
relative error near zero.

| comparison | NMSE | max absolute | relative max |
|---|---:|---:|---:|
| MMQ16 vs current full token outputs | 7.89852e-5 | .263842 | .008577 |
| MMQ16 vs independent CPU FP64 sample | 8.13754e-5 | .169381 | .007786 |
| Current vs independent CPU FP64 sample | 8.45795e-5 | .230387 | .010590 |

The independent oracle uses CPU GGML dequantizers (separate from both device
loaders) and FP64 accumulation on original F32 activations. It computes all2304
hidden channels for all six routes of one token from each of four streams,
then17 output coordinates per token and the routing sum. Thus it covers24full
expert FFNs at sampled output coordinates. It omits activation quantization to
measure both paths against the same independent unquantized target. This is
not model-level quality validation.

A separate unchanged native fallback scenario uses four independently owned
canonical native FP4 experts,18routes/expert, same72route input interface:
8.209240ms, all route outputs finite and bitwise equal to production q1.
This is a fallback correctness check, not a comparable compact payload timing.

Initial fixture execution stopped on an overstrict assertion requiring sorted
within-expert chronological order. The existing grouping helper does not promise
that order. The accepted fixture instead validates each group's exact expert,
all three source queries, source/destination map agreement and bounds; no
candidate kernel changed. The accepted run exited0 under the shared GPU lock
and timeout90s, with no full model resident and explicit root coordination.

## Reproduce

Build/link only (safe while a server owns GPU; creates a private executable):

```sh
python3 tests/runtime/build_triple_expert_mmq16.py --build /home/llm-server/ds41-adaptive-runtime/build/server --output /home/llm-server/.cache/ds41-runs/triple-expert-mmq16
```

Only after the server owner explicitly releases the GPU window:

```sh
flock -w120 ~/.cache/ds41-gpu.lock timeout 90s ~/.cache/ds41-runs/triple-expert-mmq16/triple-expert-mmq16
```
