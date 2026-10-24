# Exact FP8-bound/BF16-refine head screen

The host-mediated q3 pipeline is rejected for integration: **8.364ms versus5.800ms** maintained BF16, including conservative full-head fallbacks. Q1 saves0.711ms, below the desired2–3ms. The residual bound does prune usefully, but GPU bandwidth savings alone do not pay for this implementation's transfers, host scans, serial refinement passes and fallbacks. No production dispatch, quality gate, weights, memory cap or admission changed.

## Real inputs and candidate bounds

The head is the actual129280×5120 BF16 tensor from `/home/llm-server/llm-lab/cache/hnsw-vocab/capture-v1/head5120.bf16`,1,323,827,200bytes, SHA256 `12f45f83b1a1cd9f440f48f2d5a8b7b38b0a71fc9b35b7f9b7de7c4d81673508`. Capture requests identify the official1017 prepared checkpoint. The existing551 real target-head input vectors and full F32 output logits accompany this head. This is a conditional cohort from that workload, not broad model-quality evidence.

`bench/fp8_vocab_bounds.py` encodes the head in existing GGML native MXFP8: E4M3FN codes, E8M0 power-of-two scale per32,264bytes per256values. Two1024-row chunks are independently checked against existing C GGML quantization/dequantization. The transformed tensor is682,598,400bytes. It is diagnostic ownership here, not a new checkpoint format.

For original row `w`, decoded coarse row `c`, query `x`, the mathematical residual is bounded by `||w-c||₂ ||x||₂`. Positive F64 norm sums are inflated above their rounding error. F32 dot error uses `gamma(n)=n*u/(1-n*u)`, `u=2^-24`, and deliberately broad `n=2*5120+256=10496`; this covers multiply/add and reductions rather than relying on observed empirical differences. The absolute FTZ allowance is `n*FLT_MIN`. Nonfinite, subnormal-input and possible overflow cases reject this standalone screen; a production implementation would need the maintained-head fallback for them. CPU diagnostics separately include F64 dot error.

On64 evenly spaced captured vectors, the CPU F64/coarse diagnostic retains median2, p90=43.1, max667 candidates after refining the coarse winner. Without that initial BF16 refinement, median8, p90=957.5, max13466 remain. All recorded F32 winners and independent F64 winners remain. A final mathematical-winner interval certificate succeeds59/64; five intervals overlap and require a full-head fallback if relying on this broad bound rather than identical refinement arithmetic. See `cpu-summary.json` for selected indices and all counts.

## Complete GPU pipeline and exactness checks

`bench/fp8_vocab_exact.cpp` uses the maintained GGML native MXFP8 coarse matmul. It reads coarse scores to the host, refines their argmax, constructs a conservative candidate list, refines candidates from the original BF16 weights, and applies a strict interval dominance certificate. Every transfer, synchronization, host pruning scan, candidate refinement, certificate and required full-head rerun is included in pipeline walltime. Baseline walltime is the synchronous maintained BF16 matmul; its full reference-score download is outside baseline timing. Warmups and input uploads are outside both timings.

Indexed BF16 refinement mirrors the existing HIP MMVF order: float2 inputs, two ordered FMA updates per pair, XOR warp reduction and second warp reduction. Q1 uses256threads; q3 uses128threads, matching the current gfx1151 vocabulary policy. Every refined candidate score is checked **bit for bit** against the actual full GGML output. Every final ID is checked against stable first-index full-head argmax. The pipeline still uses a reduction-independent conservative certificate: candidate/native dot intervals may differ by twice the F32 dot bound, and any overlap or tie triggers the actual full-head rerun. This is stricter than relying on the matching arithmetic, and explains the higher fallback count than the F64-only CPU screen.

The q1 screen uses64 evenly spaced actual vectors. Q3 uses64 groups of three adjacent actual vectors. These are real inputs, but their grouping is not asserted to be actual same-round verifier trios. An overlap in any q3 lane triggers one whole q3 fallback.

| Width | Mean BF16 | Coarse only | Complete pipeline | Full-head fallback rounds | Candidates/round mean / max |
|---|---:|---:|---:|---:|---:|
|1|5.297ms|2.951ms|4.587ms|9/64|40.0 /680|
|3|5.800ms|3.879ms|8.364ms|20/64|99.7 /905|

All128 measured cases pass exact final ID and exact candidate score checks. Raw per-case results are in `gpu-results.json`. A prior q1 run relying on matched refinement arithmetic without the conservative final interval fallback took3.813ms; this is **not** the fallback-inclusive result above. Q3 shares weights across lanes and cannot inherit the q1 bandwidth saving.

The coarse q3 scan alone leaves only1.92ms versus the maintained full head. Device-side compaction/refinement could remove host overhead, but that is not a demonstrated complete-pipeline gain, and this screen does not justify a new runtime operator or broad framework.

## Production admission would still be required

Any future FP8 transform (~0.636GiB) and residual metadata must be serialized into the existing admitted decode scratch/constant-transform bank, with explicit physical sizing, retirement before prefill, invalidation before backing retirement and replay-safe lifetime. The existing12.5GiB cap and prefill obligation must remain unchanged; this cannot be permanent unaccounted ownership, a future-reserve loan, or displacement hidden from expert-cache accounting. No such integration is present or recommended from this host-pipeline result.

## Reproduction

All substantial CPU/build/GPU work used the exclusive shared lock. No full model was loaded. The GPU helper links existing root backend libraries read-only and builds only its standalone HIP TU; it does not change the root build.

```sh
flock /home/llm-server/.cache/ds41-gpu.lock env OPENBLAS_NUM_THREADS=16 OMP_NUM_THREADS=16 \
 /home/llm-server/llm-lab/envs/hnsw-vocab/bin/python bench/fp8_vocab_bounds.py \
 --output /home/llm-server/.cache/ds41-runs/exact-fp8-vocab-cpu-repro
flock /home/llm-server/.cache/ds41-gpu.lock python3 bench/run_fp8_vocab_exact.py \
 --backend-build /home/llm-server/ds41-adaptive-runtime/build/server \
 --output /home/llm-server/.cache/ds41-runs/exact-fp8-vocab-gpu-repro
```

The committed helper was additionally smoke-tested after adding explicit unsupported-range assertions. That eight-case smoke confirms the final source and helper, rather than supplying another performance comparison. The measured64-case results preceded those assertion-only checks.
