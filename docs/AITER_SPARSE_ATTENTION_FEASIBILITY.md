# AITER sparse attention on gfx1151, 2026-10-20

The unmodified plain Triton sparse-attention kernel runs correctly on this GPU,
but the tested configurations are slower than the existing Lucebox WMMA path.
This rejects these configurations, not AITER as a whole.

Source: `ROCm/aiter` commit
`9e2884545438cb1b5e6dbe86cad7264ca1a8bf09`, file
`aiter/ops/triton/_triton_kernels/attention/pa_decode_sparse.py`, function
`_pa_decode_sparse`. Local checkout: `~/llm-lab/src/aiter-attention-review`.
Kernel SHA256: `7df942a9f87e5d7b686f0b10379c2f9e535ffd338d7372a3008af74c3b7b8bdc`.
The probe imports this source directly and avoids importing/building AITER's
unrelated compiled extensions. No vendor source changes were made.

| Resident component | Queries | Configuration | Time |
|---|---:|---|---:|
| AITER plain Triton | 8,192 | 16 heads/tile, 64 keys/tile, 4 warps | 936.92 ms |
| AITER plain Triton | 512 | 16 heads/tile, 32 keys/tile, 8 warps | 21.46 ms |
| Existing WMMA, historical matched shape | 512 | 32 heads/CTA, 16 keys, 16 waves | about 9.9 ms |
| Existing WMMA, current isolated library | 8,192 | same | 141.92–143.33 ms |

All shapes use 64 query heads, D=512, one shared latent KV head, 128 contiguous
raw rows plus 512 distinct shuffled compressed rows per query, a 64K prefix,
and per-head sinks. AITER uses one KV split: no split-combine kernel is needed.
The direct kernel accepts an F32 destination, despite the public Python wrapper
requiring the same dtype as Q. Independent double-precision oracle checks on
three query positions pass: NMSE about 4e-8, maximum absolute error below 2.1e-5.

This is a feasibility screen, not numerical parity with GGML. Upstream multiplies
Q by the scale before rounding it to F16; GGML converts Q to F16 before its
post-dot F32 scale. AITER timings exclude Q conversion, index preparation and
rotary transforms. Including those costs cannot rescue this negative result.

Software: PyTorch `2.13.0+git733fca1`, Triton `3.8.0`, gfx1151/wave32. The second
configuration compiles to **256 VGPRs, 188 spills, 32,768 bytes LDS**. Its emitted
ISA contains WMMA instructions (144 static occurrences), but also 119 static
scratch-load instructions. Merely compiling matrix instructions is insufficient
to establish an efficient schedule. Resource metadata for the original 936 ms
configuration was not captured; do not attribute its exact slowdown to the
second configuration's resource counts.

Reproduce the bounded second case, with the shared GPU lock:

```sh
flock -w 60 ~/llm-lab/run/suite.lock timeout 600 \
  env OMP_NUM_THREADS=32 \
  LD_LIBRARY_PATH=$HOME/llm-lab/builds/mpi-compat/install/lib:$HOME/llm-lab/builds/rocm-compat/opt/rocm/lib \
  gdb --batch -ex 'set print thread-events off' -ex run \
  --args ~/llm-lab/envs/vllm-qwen27/bin/python \
  ~/ds41-pinned-pressure/experiments/probe_aiter_sparse_attention.py \
  --tokens 512 --block-h 16 --block-k 32 --warps 8 \
  --output ~/ds41-pinned-pressure/records/aiter-attention-h16-k32-w8-n512.json
```

Saved records contain the exact shape, oracle errors, source hash, versions and
compiler metadata. The original 8,192-row result was retained from its GDB
terminal output in an explicitly labeled observed-result record.
