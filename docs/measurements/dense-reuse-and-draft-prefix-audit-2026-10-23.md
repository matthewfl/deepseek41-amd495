Existing dense-kernel and draft-prefix reuse audit
=================================================

CPU-only source inspection while the current settings grid owns the GPU lock.
No new kernel, build, timing or quality claim.

The cloned Lucebox source at
`~/llm-lab/src/ds41-review/lucebox/server/deps/llama.cpp/ggml/src/ggml-cuda/mxfp8.cu`
contains the older same scalar-F32 native MXFP8 GEMV. Each lane reads one uint2
of codes per block, decodes eight weights once, and reuses them across all
activation columns. It has no alternative native FP8 WMMA implementation.
Current `runtime/deps/llama.cpp/ggml/src/ggml-cuda/mxfp8.cu` already preserves
that reuse and includes qualified q4/q5 scheduling changes.

`~/llm-lab/src/gufo/src` has no MXFP8 or FP8-WMMA kernel. Its
`models/minimax_h3/dense.hip` and Qwen image dense implementations use BF16 WMMA;
Qwen MMQ implementations accept their quantized activation contracts. These
are not drop-in replacements for native E4M3/E8M0 weights times F32 activations.
BF16 WMMA could reuse exact-representable weight values in their normal range,
but converting F32 activations introduces a new numerical boundary, WMMA
changes reduction order, and finite-range edge handling still needs a contract.
Calling such a port an existing exact-F32 kernel would be incorrect.

Prior bounded results are recorded in `mxfp8-decode-2026-10-22/README.md` and
`mxfp8-partition-2026-10-23/README.md`: rows/unroll sweeps, conservative q5 wins,
q5 split4+1 elimination, vendor TN/NN and algorithm scans. NN was slower; the
apparent vendor algorithm gain disappeared after CPU/package contention ended.
Do not repeat these as unexplored alternatives.

The earlier q3 Query-B payload measurement (43.25MB / .191ms = approximately
226GB/s) does not establish that current q4 at the observed platform power cap
is bandwidth bound. The native q4 inner loop performs 32 FMA operations per lane
per block versus q3's24, plus eight decode/scales, with four-column accumulators.
The fresh profile aggregates many shapes into `<4,4>`38.12ms/round. A bounded
next component diagnostic, only after the full-model run releases the lock,
would compare actual dominant q3/q4 shapes under the *same current power mode*,
with resident random payloads, ISA/resource inspection and measured memory/
compute counters. It should decide bandwidth versus decode/FMA issue first;
there is no identified reusable library kernel that presently promises a large
exact gain. No claim follows from changing rows/unroll again without that evidence.

Draft-prefix dependency proof
-----------------------------

The full block is computed before width selection in
`runtime/src/deepseek4/deepseek4_dspark_spec.cpp` around1792–1855. Nevertheless,
it cannot be shortened causally while retaining the same proposal arithmetic.
Official local `DeepSeek-V4.1-Flash-1017/inference/model.py`1023
`get_dspark_topk_idxs` appends every `window_size + arange(block_size)` key and
expands the identical list to **every** query. `DSparkAttention`1066 uses that
list. Native `deepseek4_graph.cpp`15748 documents full bidirectional block
visibility; around16845 the mask is zero for all block slots and only masks
padded context. Later mask-slot states therefore influence earlier hidden rows
through all three draft attention stages. They are not disposable future causal
queries. Keeping their original embeddings while omitting their intermediate
states is also invalid after the first layer.

A different truncated proposer would still be checked by strict target greedy,
but proposal equivalence and acceptance are no longer preserved. It would need
an explicitly separate proposal-recall and actual TPS experiment.

A narrower dependency-safe possibility is pruning **only the final draft
layer's unused output rows**, while retaining all final-layer K/V and all prior
layers' states. Final Q, attention output and FFN rows beyond the consumed hidden
prefix have no later attention consumer. This cannot remove the full ~10ms
core: two of three layers, final K/V and context projection remain. Even the
loose one-layer ceiling is below one third of core work; practical savings are
smaller. A future test would compare all retained hiddens against the full graph
and benchmark q2/q3/q4 before considering integration. No implementation is
proposed as sufficient to bridge the 17TPS goal on its own.
