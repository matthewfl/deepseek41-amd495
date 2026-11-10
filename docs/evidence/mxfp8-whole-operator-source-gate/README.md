# MXFP8 decode–matmul–canonical output: bounded source proposal

This is a CPU-only source assessment, not a new kernel or performance result. The newly qualified token-fast Q_B kernel establishes a request-locality lever, but remains7.696ms versus rocBLAS7.063ms in its short paired control. Current-engine physical-traffic fixtures separately measure Q_B graph9.642ms versus isolated GEMM7.442ms:2.200ms covers conversion/dispatch/ownership overhead. Those different experiments must not be subtracted across contexts to claim an achieved saving.

## Distinct whole-operator question

Can a compiler-generated operator read compressed MXFP8 weights, decode just its K tile into on-chip BF16 storage, accumulate in F32, explicitly round the result to BF16, then promote that rounded value directly into graph F32 storage? This removes global decoded-weight and BF16-result temporaries rather than changing the graph's dtype contract. Existing constant-weight-cache and Q_B→attention typed-edge audits do not test this design. The prior pure-BF16 IREE experiment explicitly excluded MXFP8 decode and F32 graph-storage restoration. The present proposal does not remove attention packing, change expert policy, or assume the entire dense/conversion profile is removable.

## Exact current semantics and storage

Current source runtime/deps/llama.cpp/ggml/src/ggml-common.h:227–240 defines **264-byte blocks**, not interleaved33-byte blocks:8E8M0 scale bytes followed by256E4M3 code bytes. Each scale covers32 consecutive weights. For flat within-row coordinate k: block=k//256, scale=(k%256)//32, code offset=8+(k%256). The row has K/256 blocks for these divisible shapes.

The exact decoder is ggml-cuda/dequantize.cuh:90–104: bit-reinterpret `(code&0x80)<<8 | (code&0x7f)<<7` as F16, promote to F32, multiply by F32 scale bits `(e+8)<<23`, then round to BF16 when storing the decoded operand. Do not substitute FNUZ FP8 interpretation, change exceptional-value handling, or omit that BF16 boundary. The model importer rejects invalid E4M3 NaNs; a reusable public operator should retain the supported-range contract and independent tests.

The current wide MXFP8 BLAS path at ggml-cuda.cu:2663–2715 allocates BF16 W, converts F32 X to BF16 when needed, runs BF16×BF16/F32-accumulation GEMM into BF16 Y, then promotes Y to graph F32. Explicit F32 precision and narrow decode/verification use other paths and are outside this proposal.

For Q_B M32768×N2048×K1280:

| Tensor or extra movement | Bytes |
|---|---:|
| Encoded immutable W |43,253,760|
| Full decoded BF16 W |83,886,080|
| Existing BF16 X |5,242,880|
| Temporary BF16 Y |134,217,728|
| Final graph F32 Y |268,435,456|
| W temporary write plus later GEMM reads, naming one traversal only |167,772,160|
| BF16 Y store plus later promotion read |268,435,456|

The last two rows identify **436,207,616 logical bytes per operator** potentially avoided; they are not measured physical DDR bytes or an additive latency prediction. Repeated CTA reads/cache reuse change actual traffic. Keep X conversion outside initially. Final F32 stores remain required. Output-B has W[M5120,K8192] with the same encoded/decoded weight totals, but much smaller Y; savings differ by role. Existing root UMC results cannot establish the candidate's physical traffic.

## Concrete compiler hook and decisive gate

Primary IREE source at commit9b906db8e3930074b62ea5deb9e5623eb6a60cae provides a concrete producer-tiling mechanism: compiler/Codegen/LLVMGPU/Passes.cpp:431–483 promotes GEMM operands, then tiles/fuses tileable operations into reduction loops; GPUApplyTilingLevel.cpp:62–83 invokes applyTileAndFuseToEachRoot. Subsequent Thread/Subgroup levels also fuse producers; consumer fusion is explicitly disabled there. GPUPromoteMatmulOperands.cpp inserts derived-thread-config copies. This establishes an available fusion mechanism, **not proof that this particular blocked decoder is accepted or profitably scheduled**.

A candidate should express decode as tileable linalg.generic over[m,K/256,256], reading code at physical8+t and scale at floor(t/32), followed by collapse_shape into the matmul operand. Use standard arithmetic/bitcasts reproducing the decoder; avoid an opaque external function that the compiler cannot tile. Keep the known matmul layout/precision and separate BF16 X. Change the existing explicit integer-RNE epilogue to return F32 obtained from its BF16-rounded value. The already-retained configured kernel proves that the canonical integer-RNE epilogue fuses today; it does not prove the added producer does.

Before any GPU experiment, a **single compile-only gate** must show:

- One kernel with byte-addressing of264-byte source blocks and correct8-byte scale prefix; no whole-W or whole-Y global temporary, producer launch, or hidden alternate precision.
- Decoding confined to the reduction/prefetch stage before LDS publication, retaining the token-fast locality mapping explicitly qualified earlier.
- F32-accumulation BF16 WMMA and canonical BF16-round→F32 stores, with input/output bounds and ABI independently checked.
- Actual resource report and spill check. Current baseline/mapped LLVM23 kernels use244VGPR,20SGPR,18432B LDS and zero private storage; additional byte extraction/scales create a real register-pressure risk near the256VGPR boundary. Scheduling may also lengthen already-important readiness/frontier intervals.

Failure to fuse, register spills, or unsupported mapping ends this fixed candidate; it does not justify a tile sweep. A successful compile still requires complete encoded-W decoder comparison, full67M canonical output/FP64 oracles, guards/immutables and matched complete-operator timings before production consideration. No claim that the compiler can automatically recover original packet ordering is made.

## Ownership and budget

Retain read ownership of the original immutable MXFP8 model tensor until stream completion. BF16 X remains current pool-owned scratch; destination remains the existing F32 graph allocation. The operator must not persist or publish decoded W, modify model storage, create per-sequence expert metadata, or bypass pool accounting/graph capture. Graph-capture replay must retain all source/destination addresses and actual backing lifetimes exactly as the current BLAS wrapper does.

Q_B alone occupies44.116s of the fresh1043.476s traced HTTP run. Even eliminating its entire non-GEMM overhead cannot close the whole1000TPS gap. Broader applicability to Output-B, Output-A/shared projections could matter, but requires role-specific decoder support, output contracts and complete-cost evidence; dense255.979s plus conversions63.525s is **not** an eligible savings budget. This source gate justifies at most one model-free whole-Q_B compile/oracle experiment after approval, with no production implementation yet.

Primary source URL prefix: https://github.com/iree-org/iree/blob/9b906db8e3930074b62ea5deb9e5623eb6a60cae/compiler/src/iree/compiler/. Source snapshots are retained in ~/.cache/ds41-runs/iree-qb-late-raster-v1/source-fusion. The installed compiler is a separately pinned wheel; this source-reference version distinction remains explicit.
