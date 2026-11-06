# Default-off fused64 actual operator gate

Runtime candidate: `bfed344e`. Enable explicitly with `GGML_CUDA_DS41_PREFILL_FUSED64=1`; default remains off. No serving/model-quality qualification is claimed. The completed previous full run remains 450.375 aggregate TPS; this local result does not complete the 1000 TPS goal.

The actual GGML FLASH_ATTN_EXT graph uses the mandatory provider, conservative existing two-pass workspace, owned capture/replay, both supported F32 Q layouts, F16 shared K/V, causal top512 selection and raw128 visibility. Tests cover 131072 context, ratio2, partial/empty selection counts, zero/prior128 raw history, sinks and post inverse-RoPE. Full outputs are compared with the existing backend and independent FP64 spots. Every case exits normally, with four captures/eight replays/zero fallbacks; Q-layout and replay outputs match exactly. Online F16 probabilities are a numerical reorder, not bit-identical to the unfused reference.

| Actual operator case | Old median ms | Fused median ms | Ratio |
|---|---:|---:|---:|
| 1024, forward + inverse RoPE, full-span IDs | 15.3984 | 10.0561 | 1.531x |
| 2048, forward + inverse RoPE, valid subset-span IDs | 32.8619 | 21.8078 | 1.507x |
| 2048, inverse-only, full-span IDs | 30.5726 | 20.0865 | 1.522x |

HIP events include the whole operator, including pack/preprocessing and post-RoPE. Four alternating windows each contain five computes. These deterministic random-data cases are not actual model selections. `operator-1024` is retained for numerical/replay evidence only: its timing accidentally used partial selected counts and is excluded above. Corrected full-span cases use 512 unique causal IDs spanning the backing history. No timing was discarded to choose the reported median.

The integrated kernel has 188 VGPR, 28 SGPR, 57,632 bytes LDS, zero private bytes and no scratch instructions. Inverse-RoPE has 8 VGPR, 8 SGPR, no LDS/private bytes. Native instructions are F16 WMMA. Do not infer measured occupancy from these resource counts. The existing conservative workspace remains 251,920,384 bytes at T1024 and 503,840,768 at T2048; the provider peak/budget receipts are in each log. No admission credits or capacity changes were introduced.

`receipt.json` records hashes, medians and provenance. `build.json` retains the exact private TU compile/link commands. Its recorded source commit precedes the modified integration and it omits the new header hash; the receipt explicitly records this limitation. Three comment-only header edits followed compilation, with no executable-token changes. Root must separately record the production rebuild/native resource identity; this private object is not a production build receipt.

Reproduce host fixtures with `bench/run_check_prefill_fused64_operator.py --backend <private-candidate-libggml-hip.so> --tokens 1024 --tag=-fullspan`, and `--tokens 2048 --inverse-only --tag=-inverse-fullspan` in a fresh artifact directory. Use the runner's recorded command/environment for exact syntax. Serialize through the shared GPU flock.

Main paired build after cherry-picking the runtime and fixture commits:

```sh
flock -w300 /home/llm-server/.cache/ds41-gpu.lock timeout 240 cmake --build /home/llm-server/ds41-adaptive-runtime/build/server --target ds41-server ds41-prefill-owner-sizing -j32
```

Production remains gated by the existing shape/stride/precision/WMMA policy and default-off opt-in. The next full fresh four-stream run must establish actual benefit, complete admission and model/runtime behavior. No further attention tuning is included here.
