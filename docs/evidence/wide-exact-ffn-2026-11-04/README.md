Numerical-only wide exact FFN, 2026-11-04

`launch_batched_wide` exposes the unchanged route-major kernels through72routes.
`wide_workspace_bytes` and `wide_workspace_from_buffer` size every route-major
field, including Q8 input and native activation rows. Legacy `launch_batched`
retains32-route admission; existing one-token workspace APIs are unchanged.
There is no graph dispatch change, journal handling, row-owner admission or
speculative transaction integration in this commit. Numerical helpers take no
journal arguments. Cohort graph admission must separately require validated
max12-row owners and all cumulative journal images; existing five-row capture
contracts must not be widened implicitly. No host routing readback/heuristic.

Fixture: 5120x2304, six routes/token, q8/q12, full/partial/disjoint overlap,
independent expert payloads, mixed nativeFP4 and compactIQ2/Q2 pointers, distinct
inputs/token and zero routing weights. All route outputs are bitwise equal to
independent production q1 launches AND existing launch_batched in four-token
chunks. The256-byte workspace suffix guard is intact. Legacy48-route and new
73-route calls reject before launch. This checks the full routed FFN; final
shared combine is outside the numerical helper and unchanged.

Build from repository root:

```sh
hipcc -O3 -UNDEBUG -DGGML_USE_HIP --offload-arch=gfx1151 -std=c++20 \
 -Iruntime/deps/llama.cpp/ggml/src -Iruntime/deps/llama.cpp/ggml/include \
 tests/runtime/check_wide_exact_ffn.cu -o ~/.cache/ds41-runs/wide-exact-ffn
flock -w120 ~/.cache/ds41-gpu.lock timeout90s ~/.cache/ds41-runs/wide-exact-ffn
```

All six cases passed. HIP event medians with alternating order and seven retained
samples: wide launch1.02-1.08x versus four-row internal chunks. q8disjoint3.46ms,
q12disjoint5.00ms. Earlier identical shape/payload-pattern bulk WMMA measurements
were13.79/19.37ms respectively; these are cross-run comparisons, not paired
confidence estimates. Full-overlap q12 still favors bulk (~2.13ms versus wide
4.51ms), so a future multiplicity-aware selection may help; no selection policy
or accuracy tradeoff is introduced here. No model was loaded; shared GPU flock
was used; no installed library was changed.
