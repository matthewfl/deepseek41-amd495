# One current production Q2 BIG ATT: prepared source protocol

Planning/source inspection only; no build, GPU launch or new kernel. This targets the **generic production** `mmb_routed_kernel<128,128,32,64,42,false>`, not the older q2_register_down clone. Current source-normalization distinction is recorded in [down next gate](down-projection-next-gate.md).

## Frozen existing entry point

`~/.cache/ds41-runs/iq2-selector-production-qualification-v1/check-selector-ffn --run ~/.cache/ds41-runs/prefill-native-big-payloads` already executes a real packed8192 high-level graph on E384/D5120/H2304/top6, authentic48native payloads, finite20distinct IQ2 basehalfs/row, full crossprocess canonical output/hidden/routed/reference bytes, poisoned buffers, two captures/replays, source immutability and physical refunds. Its candidate directory contains the exact current public backend (no private configure API): libggml-hip.so.0 SHA256d42af260b1ecea6d3c99787dcbe033967b2a4bd728daffbe7fb65cfe4bd0bef3. Device-object SHA256c382e33160a13dc979dc1e1bb5a31c79bc9324f3f503fddfefff383c3ddf8420. The existing qualification plan pins allfourDSOs and hostbinary.

External reference is `.../run-v1/canonical-full-reference.bin`,1,905,197,796bytes, SHA25613ada8c531bcda94ceef58336a2fb849f799b81317c8a34a1f3ae9e537c74c56. Use DS41_SELECTOR_REFERENCE pointing there and leave DS41_SELECTOR_RECORD unset. The existing binary can be traced as-is, but its full Q2 descriptor grid may exceed a64MiBATT buffer. Therefore do not blindly capture its full grid or substitute a copied helper.

## Minimum host-only derivative

Generate a new copy of frozen `fixture.cpp`; preserve all existing checks and compiled device library. No MMB TU/module/kernel change. One host C++ compilation/link using the qualified plan is sufficient, after parent release. Keep the original capture graph and graphExec alive past `POST_QUALIFICATION` instead of destroying them at the end of the capture block. While enumerating its nodes, locate **exactly one** Q2BIG node, recognizing either its demangled full template or mangled `mmb_routed_kernelILi128ELi128ELi32ELi64ELi42ELb0`. Retain its hipKernelNodeParams without altering any arguments. Require nonnull function/kernelParams and the expected256threads/grid40×769/zero dynamicLDS. The module owns its36,864BstaticLDS. Parameters remain valid only while that graph and all original tensor owners remain alive.

After the final existing `execute(1,true); validate()` (sixth complete FFN execution), and before source/weight immutability/refund teardown:

1. Read the already completed bounds/formats/desc_big metadata. Choose the compact-format16 expert with the largest q having at least one full128 tile. Select **up to8 full descriptors** for that expert from the ORIGINAL big list; record expert,q,descriptor indices/tile numbers/count. Preserve bounds/ids/pointers/hidden/routed and full769 descriptor capacity. All other descriptors become UINT32_MAX. This bounds real work to at most320CTAs while retaining current kernel/args/shape and sentinel exit behavior; no format confusion or fakezero output.
2. Upload the filtered769words outside capture. Use the retained Q2BIG node params to create a new one-node graph and instantiate it while the original graph remains alive (kernel arguments copied by HIP). Do not modify the original full graph. The single-node graph invokes the exact actual backend function, not a benchmark decoder.
3. Launch oncewarm and fence, then once selected and fence. Restore the exact original desc_big words, call the existing full scratch/output/reference validator, then destroy the one-node graph/exec and original graph/exec before existing owner teardown/refund. The selected down simply rewrites the same routed entries with the same answers. Unselected output owners are untouched, and all source/hidden/ids remain unchanged.
4. No timing loops and no throughput claim. Both targeted launches include only the original Q2 kernel. Full operation/oracle checks precede profiling and still run after restoration. No callback workers or extra kernels are introduced by the host hook; fences are diagnostic launch-completion checks, not a serving change.

Deterministic Q2BIG matching ordinals are initialexecute1, two numericalexecutes2/3, graphreplays4/5, finalpostexecute6, targetedwarm7, selected8. Stream capture itself enqueues no executed dispatch. **Verify** complete kernel trace; do not accept8 without confirming IDs/order/target metadata. selector_guard_checks launches selector GU only, not Q2. If the runtime emits extra Q2 executions, stop/review trace before any repeat; no numeric/oracle changes.

## One proposed profiler command after qualification

Use the already working SDK7.14/AQL/ATT provider from `iq2-gu-att/provider`, not system rocprof or selected-regions callbacks. LD_LIBRARY_PATH begins with the four frozen candidateDSOs, then that provider, prefill-gu-counters/provider, SDKlib and /opt/rocm/lib. No other root/backend library directory may precede the frozen candidate. Unset unrelated capture/debug dump variables.

```text
python3 ~/.cache/ds41-sdk-attach-7.14/bin/rocprofv3
 --rocm-root ~/.cache/ds41-sdk-attach-7.14
 --att true --att-library-path ~/.cache/ds41-runs/iq2-gu-att/provider
 --att-target-cu 1 --att-simd-select 0 --att-shader-engine-mask 1
 --att-buffer-size 67108864
 --kernel-include-regex 'mmb_routed_kernel<128, 128, 32, 64, 42, false>'
 --kernel-iteration-range 8 --kernel-trace --disable-signal-handlers true
 --output-format csv --output-directory NEW_ARTIFACT/capture
 --output-file current-q2-big -- NEW_HOST_DERIVATIVE --run NATIVE_PAYLOAD_DIR
```

One parent-controlled process group, both existing GPU/build locks, flock-w300 and bounded wall timeout; termination must kill/reap descendants before releasing locks. No profiler nested under GDB. Ordinary GDB full-oracle pass of the host derivative precedes ATT if parent authorizes execution. Existing capture/replay checks remain enabled, so no separate kernel compilation or graph framework is needed.

## Acceptance and actual question

Capture exactly one kernel with Q2BIG symbol/grid and selectedordinal8. Captured object/function .text and metadata must match the frozen candidate object (PC relocation/othermodule IDs checked explicitly), not merely the older clone. Decode complete waves, separate sentinels, require1152WMMA/full real wave (K2304/16×TM2×TN4), normal termination and no truncation/unknownPC warnings. This is a warm, filtered-expert **current-body** sample, not full-grid/server throughput/global idle.

Classify current repeated qs/dm/scale preparation waits, operand LDS, WMMA and store/control sites. Compare their instruction/dependency placement with the copied Q2 helper only after mapping actual PCs; do not transfer its4.7M overlapping stall total to this kernel. This specifically answers whether generic-wrapper lowering introduces a distinct dominant dependency chain, or simply extra guarded paths not taken. It is not authorization to retry the already-negative scale-word prefetch, another tile sweep, or native-down capture. Source protocol is ready; derivative implementation/build/execution await parent approval.
