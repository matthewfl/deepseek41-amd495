# 64K performance acceptance and architectural work

The adaptive runtime must measure **at least 500 tokens/s full uncached prefill and 10 tokens/s decode after at least 65,536 input tokens**. Short warm component tests do not satisfy either requirement. Use the frozen source-review prompt, zero reused prefix, at least 128 generated tokens, actual decode-forward count excluding the first prefill-supplied token, and a fresh-server confirmation. Each benchmark request is limited to 600 seconds. Manual launch only.

The existing Lucebox engine `5da14bb` already measured 501.25–502.76 prefill TPS and 11.41–11.64 decode steps/s using the calibrated ROCMFP2S-IM1017 checkpoint. This proves feasibility for that precision/workload, not for the new adaptive engine or official-format quality. Preserve that checkout and its evidence. The current adaptive engine reaches only about 2.6 tiny-context warm decode TPS and 5 tiny-prefill TPS; there is no passing adaptive 64K result.

Prioritize architectural changes over small isolated speedups:

1. Replace per-row projections and per32 grouped accumulation with bulk matrix-core GEMMs for prefill. Benchmark saved actual expert inputs at representative per-expert batch sizes. Retain original weight encodings as canonical data; transient or bounded resident BF16 compute expansions change accumulation order and require numerical qualification. Fuse gate/up and activation preparation where useful. Expanded expert collections cannot fit in RAM and must not become an unbounded cache.
2. Batch expert dispatch across routed rows, avoiding repeated GPU-to-CPU synchronizations, dynamic `where` calls and Python work per expert. Reuse the existing fast engine's packed WMMA and route-indexed kernels rather than writing another scalar GEMV. The compiled execution interface must support immutable per-expert representation pointers and retain their leases through completion.
3. Replace tens of thousands of eager launches per decode token with a compiled layer or whole-target schedule, stable KV shapes, persistent workspaces and explicit graph replay boundaries. Source arithmetic comparisons remain required; exact source reduction association is not a reason to prohibit an explicitly measured alternative.
4. Make the working set fit: native main experts total roughly269 GiB, exceeding physical RAM. Evaluate a qualified compact base plus streamed native hot experts and bounded MTP/KV/workspaces. Report precision and quality changes explicitly. Current local FP2 calibration failures remain failures; do not silently relax their thresholds. A global quality/performance frontier is needed alongside conservative local selection.
5. Reuse fast attention, dependency-cone prefill scheduling, Engram I/O overlap and memory-lifetime techniques already qualified in Lucebox. Adapting the engine must preserve the requested adaptive behavior; running the old binary alone is not completion.

`experiments/check_bulk_expert_prefill.py` starts the bulk GEMM feasibility comparison using one real expert and captured inputs. It compares native, per32 grouped, transient full GEMM and resident fused gate/up GEMM. Repeated rows establish component performance and local numerical error only, not independent calibration coverage or full-model quality. Include conversion costs in transient timings and account for resident expanded bytes separately. Reject pathways that cannot plausibly meet the full-model budget before expensive full-weight trials.

At 500 prefill TPS, 65,536 tokens must finish in at most131.072 seconds. At10 decode TPS, the average decode-forward budget is100 ms. Decompose full-request elapsed time into compute, dispatch, Engram I/O, expert faults and memory pressure; summed kernel timings cannot substitute for elapsed TPS. Report strict decode separately from any MTP-assisted emitted-token rate.

## First bulk execution screen

Measured single real layer36 expert76, using nine saved routed inputs repeated to128/512rows. Median elapsed milliseconds (three repetitions):

| Rows | Native integer FP4 | Per32 grouped | Transient full GEMM | Resident fused gate/up GEMM |
| --- | ---: | ---: | ---: | ---: |
|128|43.74|27.06|2.39|0.905|
|512|166.97|101.49|4.52|2.389|

Transient includes expansion each call; resident excludes initial expansion and holds70,778,880 extra bytes for this expert. Both bulk modes differ in BF16 output elements, with complete-FFN NMSE about7.45e-9 relative to native on these inputs. This is not full-model quality approval. Evidence: `records/bulk-expert-prefill.json`. The bulk transient path is18–37times faster than native here, making it a materially larger opportunity than the preceding incremental work. No adaptive64K TPS claim follows from these timings.

## Integrated bulk mode admission

Manual experimental `--bulk-prefill-gemm --stable-routing` enables full GEMMs for both dense FP8 and native FP4 experts at initial prefill only. It uses the existing bounded dense cache and transient expert workspace, retains official weight bytes, and leaves decode/MTP verification on their existing native operators. It is mutually exclusive with the per32 grouped CLI options. This profile changes accumulation order and is **not quality-qualified or a new default**.

The57-token whole-target isolation (`records/bulk-target-prefill-isolated.json`) found substantial final distribution differences: expert-only TV0.0757, dense-only0.2899, combined0.1595, relative to native. All chose the same first token. Returning to native reproduced logits exactly (TV0), supporting repeatability of the comparison. These are numerical screens, not a benchmark establishing task quality. Times and expert disk-load counts vary strongly across the ordered runs; do not quote their ratios as controlled speedups. Combined prefill was7.99TPS on this short request, far below the64K target.

Source inspection also identified architectural restrictions: continuation chunks are currently limited to five tokens (verification), and continuation attention iterates token by token. Reference sparse attention separately loops over16-query/64-key blocks in Python. Simply increasing HTTP context allocation cannot produce a competitive64K prefill. A compiled, memory-bounded layer-major prefill and fused sparse attention are required.

An earlier official TileLang kernel compiled but failed launch. Its cached generated HIP uses shared-memory offsets exceeding140KiB, while this GPU has64KiB shared memory per workgroup. `experiments/ds41_attention_tiled.py` adapts the released64-key online algorithm to16-head groups and256-dimension slices with a smaller shared footprint. Qualification is pending; do not select it merely because it compiles. Original checkpoint code and the preserved Lucebox baseline remain unchanged.
