# Current 128K dense stages: selected production attribution

Scope: completed four-fresh-131072 profile, capacity401408/four slots, member2048/packed8192, unchanged activation policy. Whole HTTP wall1350.421419s,388.240287 aggregate TPS; dense-family kernel sum270.081631s. This is distinct from historical unprofiled401.849TPS. The attached receipt covers98 GEMMs in selected early/middle/late layer8 prepare/packed phases and middle layer14 Engram prepare. It is not a full per-role census.

Dispatch IDs, source graph order, prepared tensor metadata, conversion grids and GEMM grids jointly establish roles. CSV file order is not launch order: sort by Dispatch_Id. Source: deepseek4_graph.cpp build_mla_qkv_projection, build_mla_output_projection, build_shared_ffn, indexer query construction; deepseek4_engram_apply.cpp Engram WKV; ggml-cuda.cu MXFP8 conversion/GEMM branch and higher-dimension loop.

|Role|M output × N queries × K input|Selected GEMM ms|Useful TF/s|GEMM minimum MB|MT128 retiled operand MB|
|---|---|---:|---:|---:|---:|
|Q_A|1280×2048×5120|1.385–1.471|18.25–19.39|39.32|not used here|
|Q_B|32768×2048×1280|7.895–9.713|17.69–21.76|223.347|2818.572|
|output A, eight distinct groups|8×(1024×2048×4096)|1.033–1.688 per group|10.18–16.62|234.881 total|2181.038 total|
|output B|5120×2048×8192|9.794–10.217|16.82–17.54|138.412|2705.326|
|shared gate/up, two projections|2×(2304×8192×5120)|10.158–11.160 each|17.32–19.03|290.456 total|6115.295 total|
|shared down|5120×8192×2304|9.716–10.613|18.21–19.89|145.228|3103.785|
|Engram WKV|25600×2048×6144|38.226|16.85|444.596|10171.187|
|HC, each|24×2048×20480|3.05–3.44|0.585–0.659|169.935 F32|not BF16 MT128|
|indexer query|4096×1023/2048×1280|3.373/8.147–8.916|2.41–3.18|different F32-output path|not BF16 MT128|

Ordinary MXFP8 projections decode weights exactly into BF16, round F32 activations to BF16, accumulate F32, write BF16 then promote to F32. These are useful dot FLOPs, not issued/padded FLOPs. HC uses F32 scalar FMA; the indexer explicitly requests F32 output for its precision-sensitive top-K path and selects a scalar BF16-input/F32-output library kernel. Router and compressor/key weights are already BF16. Output A's eight matrices have different weights; they are not eight reloads of one matrix. Its noncontiguous F32 input also requires CUDA 2D packing before conversion, potentially absent from kernel-only trace.

Full-profile symbol totals must not be mislabeled as roles: the5672-call/71.143s BF16 symbol serves both Q_B and Engram. The53974-call/64.216s symbol serves output A, Q_A, KV/compressors, router and shared down. The10704-call/35.527s F32 symbol is skinny HC. Thus approximate3.87PF/270s is a mixed-family rate, not a BF16 GEMM efficiency measurement. Selected ordinary BF16 projections already achieve roughly17–22TF/s; output A and exceptional scalar shapes explain part of the aggregate gap. Existing exhaustive rocBLAS45-solution and hipBLASLt coverage found no material stable improvement on outputB/sharedGU; do not repeat tuning from a14TF aggregate.

## Bytes and budgets

All MB/GB are decimal. For M,N,K, useful FLOPs=2MNK. BF16 GEMM one-pass payload=2MK+2KN+2MN. MT128 tiled operand proxy=2MK ceil(N/128)+2KN ceil(M/128)+2MN. The latter counts logical tile requests, not actual DDR: cache hits, transaction amplification and implementation details intervene. MXFP8 conversion pipeline minimum=MK×33/32+4MK+8KN+8MN; output A additionally packs F32 input, adding8KN. F32 HC minimum=4MK+4KN+4MN. Receipt ratios divide these analytic bytes by GEMM duration; they are **not measured bandwidth** and conversion time is not charged to that denominator.

At1000 aggregate TPS the same524288 tokens must complete in524.288s, versus1350.421s observed (2.576×). Even deleting all270.082s dense kernels saves only20.0% of observed wall under an additive/no-overlap bound; it cannot attain1000 alone. A2× dense speedup saves at most135.041s, giving431.4TPS. These are Amdahl bounds, not scheduling predictions. For individual stages use max(memory lower bound, compute lower bound), not their sum: transfers and arithmetic can overlap. The245.314GB/s streaming reference implies optimistic Q_B GEMM payload time0.910ms versus7.90–9.71ms observed, but that minimum does not establish actual DDR traffic or idle execution.

## One existing no-build Q_B counter pass

Frozen executable: ~/.cache/ds41-runs/ck-wmma-dense-v3/check-ck-wmma-dense --run. Its first operation is Q_B32768×2048×1280, BF16 input/output,F32 accumulation,TN. Existing launcher/filter recipe: ~/.cache/ds41-runs/dense-qb-rocblas-att/run.sh. Use SDK7.14 provider with only GCEA_RDRAM_SIZE_REQ_sum and GCEA_WDRAM_SIZE_REQ_sum, exact anchored first rocBLAS kernel name and iteration1; accept dispatch1 only after trace verifies grid32768×16/workgroup128. Other later kernels can match iteration-per-name, so reject them from analysis. Convert request counters by32B. Parent owns execution; this document does not claim a counter result.

Q_B pure-GEMM minimum reads89.128960MB (W83.886080+X5.242880), writes134.217728MB. MT128 retiled logical reads2684.354560MB, writes134.217728MB. Compare measured requests and counter duration to both scopes and245.314GB/s. Correction after actual-GGML control: all four source-attributed selected serving Q_B symbols are SIA1/SU32/SUM0/SUS256/MKFGSU256 and match the frozen fixture exactly. Earlier prose incorrectly labeled serving SIA3/SUM256; the attached raw symbols were correct. See qb-control-result.json and qb-control-result.md.

Near-roof measured traffic would require reducing traffic/reuse rather than merely adding prefetch. Low traffic plus vmcnt waits instead permits latency/parallelism/cache/LDS operand-delivery explanations; it does not prove a DDR-to-L3 overlap win. The89MB full operand-read set exceeds32MB L3, so whole-matrix residency is not a valid promise. Bounded K tiles may fit, but existing Tensile prefetch and near-limit VGPR/LDS lifetimes constrain extra overlap. HIP migration prefetch is not a guarantee of L3 placement. Existing Q_B ATT vmcnt evidence alone cannot settle bandwidth saturation.

Reproduce selected receipt: python bench/audit_selected_dense_roles.py docs/evidence/current128k-dense-role-audit/selected-phase-rows.json --output /tmp/dense-roles.json. Source-only audit; no GPU/build performed.
