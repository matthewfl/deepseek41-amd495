# Reuse owned staggered HC collapse result

A scoped graph-only copy elimination, with unchanged HC arithmetic/backend kernels. In `ds4_define_prefill_hc_pre`, the staggered branch now retains ds4_build_hc_collapse's result directly ONLY if it is GGML_OP_DS4_HC mode6, contiguous F32, no view source, and exactly `[n_embd,n_tokens,1,1]`. Every other result retains the original outer CONT. The nonstaggered strided HC-pre output view and split CONT are unchanged.

## Ownership and lifetime proof

`ggml_ds4_hc_collapse` in ggml.c creates a fresh F32 two-dimensional tensor with its own result allocation, HC/pre as sources and mode6. The CUDA mode6 dispatcher launches `ds4_hc_collapse_kernel` with const input/coefficient pointers and separate dst. Its original per-element multiply/add order is untouched. DS4_HC is not an allocator-inplace operation; this mode is not an inplace/view constructor.

Both paths still set hidden_states as an output before graph expansion. This prevents gallocr reuse of its storage; its input/coefficient dependencies remain in the graph. The output stays alive through the same graph-to-graph copy and fenced graph retirement. Borrowed residual input binding is unchanged. The unfused collapse ends in a reshape/view and fails the strict predicate, so its old materialization remains. Serving staggered HC uses LUCE_DS4_FUSE_COLLAPSE=1, matching the qualified mode6 path. The startup HC-pre producer uses this same helper.

For2048 rows the removed tensor is41,943,040B (40MiB), with at least one logical read and write of that payload for the old copy. This is not physical DDR traffic. The old prepare gap46.79s and HC-collapse kernel10.5s are NOT copy-time measurements; collapse still executes, and generic CPY service improvements must not be double-counted. No server throughput saving is predicted from this correctness gate.

## Paired maintained stager qualification

Driver63677 exited0 under one shared exclusive flock. No model load or HIP kernel build. Baseline and candidate each compile the actual graph-including maintained `tests/runtime/prefill/check_stager_executor.cpp` against identical copied current common archive and GGML DSOs. Baseline graph is98be18b9 (already qualified direct-score top-k); candidate adds only this guarded HC CONT removal. Both compile/link successfully.

GDB baseline and candidate exit normally at ratio2/hot3, four requests,2048+2048+6 bands. Inherited LUCE_DS4_FUSE_COLLAPSE=1 and fixture hc_staggered_pre=true exercise this path. Existing cache/compressor/state/features/HC, native4/compact16 authority, private journals, cancellation/retirement, ordinary exclusion and ticket-refund checks pass without changed tolerances. Both complete179,138,344B state dumps have SHA256 `32a1fda9f83e6633cae6f15a86baa46d01b3357ec960ae260f0c6bc39da8bd50`. Physical phase highwater and cap are identical2,617,640,576B. The six-row tail is included. This is synthetic two-layer operator/transaction quality, not full-model quality or a performance benchmark; elapsed GDB times are not claimed as speedups.

Source, archive, object, executable and loaded-DSO hashes plus exact commands/env/logs are retained here. Artifact directory: `~/.cache/ds41-runs/hc-collapse-direct-stager`. Large state dumps remain there; the receipt records their complete hashes. No runtime flags, precision policy or fallback policy was added.
