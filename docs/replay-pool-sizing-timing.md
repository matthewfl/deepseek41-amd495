# Replay graph-pool sizing timing

The optional maintained replay fixture measurement (`DS41_EAGER_POOL_SIZE_TIMING=1`) times only repeated host calls to `ggml_backend_cuda_size_graph_pool`, after graph descriptors/buffers are created. It does not time graph execution, signature matching or GPU work. Each result is the median of 101 batches of 20 calls; every call must return the same complete bound.

| Synthetic graph | Median ms/call | Minimum | Maximum | Scratch charge |
|---|---:|---:|---:|---:|
| 5,000 SCALE nodes | .017785 | .017333 | .018107 | 0 |
| 7,000 SCALE nodes | .024046 | .023602 | .024844 | 0 |

These measurements isolate the generic linear node walk. They do **not** measure the richer branch/shape work of a real DS41 graph, and are not a whole-serving upper bound. Nevertheless, the generic walk is far below a millisecond. An extra full exact-signature validation to skip it would be substantially more expensive than the measured scan. No sizing-cache implementation is justified by this evidence.

Only the fixture translation unit was rebuilt in the isolated `ffn17-signature` worktree, inheriting native backend compile definitions and linking current root libraries read-only (root source `840206f`). Compile/run held the shared GPU/build lock. GDB returned 0, normal exit PID 1865215; all ordinary maintained replay assertions also passed, including q1–5 dynamic codec/pointer transitions and journals. Raw log is `docs/evidence/replay-pool-sizing/gpu-gdb.log`.

Reproduce after building the maintained fixture with this optional diagnostic:

```
DS41_EAGER_POOL_SIZE_TIMING=1 python3 tools/run_gpu_test.py build/server/ds41-gpu-eager-replay
```

The test wrapper owns the shared GPU lock. The `DS41_` fixture selector survives sanitization. No model weights or server were loaded, and no production policy changed.
