# Qualify PAD8 for1024-query prefill

The existing maintained PAD8 specialization is bitwise identical to PAD0 at1024 queries with64 heads, contiguous F16 KV, moving128-row raw windows and independently selected512 compressed rows, for64K and128K histories. Full outputs are finite. Empty/partial16-key tiles, variable raw counts and disabled forward/inverse RoPE also pass. A second normal-GDB execution passes all checks and exits normally.

Alternating-order,64MiB-cache-evicted six-repeat timings from the first run:

| History | PAD0 ms | PAD8 ms | Speedup |
|---|---:|---:|---:|
| 65536 | 26.530178 | 21.427720 | 1.2381× |
| 131072 | 27.814466 | 22.549233 | 1.2335× |

The one-line production change adds1024 to the existing512/2048 launch gate. All guards remain: contiguous F16 rather than direct-paged,64 heads,indexed maskless specialization, two head groups,16 waves and unsplit. The instantiated kernel, workgroup geometry, arithmetic and resources are unchanged; this introduces no new tensor/pool owners or precision change. The benchmark adds a validated optional query selector and includes1024 in its default shape list.

Reproduce:

```sh
flock -w 180 ~/.cache/ds41-gpu.lock env DS41_ATTENTION_LDS_QUERIES=1024 python3 bench/run_screen_attention_lds_padding.py --build /home/llm-server/ds41-adaptive-runtime/build/server --output /home/llm-server/.cache/ds41-runs/attention-pad8-1024 --run
flock -w 180 ~/.cache/ds41-gpu.lock env DS41_ATTENTION_LDS_QUERIES=1024 gdb --return-child-result -q -batch -ex 'set auto-solib-add off' -ex 'set debuginfod enabled off' -ex run --args /home/llm-server/.cache/ds41-runs/attention-pad8-1024/screen
```

This is an extracted maintained-kernel qualification, not a serving TPS or whole attention-pipeline result. Full production backend compilation remains required. Source/binary hashes, both timing passes and full logs are retained alongside this note. No full model was loaded, no power or placement policy changed, and main worktree files were untouched.
