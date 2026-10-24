# Exact batched binary vocabulary scan proof

Standalone q2/q3 full129280-row packed binary matrix screen, gfx1151. Production quant_query and scan_dot copied unchanged; candidate keeps each query's int32 dot and final FP32 expression, sharing only packed weight loads. All score output bits match. Includes quantization in event timing;40 samples/mode, alternating order,128MiB pressure write before each measurement. Synthetic weights/queries; no target model and no full pipeline/rerank timing.

Results: q2 1.149289→.758381ms (saving .390907), q3 1.650826→.823516ms (saving .827311). Target graph currently builds single-lane ops, so graph grouping and graph-owned scratch pricing are still required before any production benefit. Markov draft depths remain sequential.

Reproduce under shared lock:

```sh
flock /home/llm-server/.cache/ds41-gpu.lock sh -c '/opt/rocm/bin/hipcc -O3 --offload-arch=gfx1151 tests/runtime/screen_vocab_batched_scan.hip.cpp -o /tmp/ds41-vocab-batch-screen && /tmp/ds41-vocab-batch-screen'
```

Default production path is unchanged by this proof. It does not establish whole-model speedup or quality beyond identical scan scores.

Production integration adds an opt-in `--batched-vocab 1` target graph branch for independent q2/q3 columns only; any requested exact-logit lane retains the prior path. Draft Markov depths and q1/q4/q5 remain unchanged. Multi-query scratch resides in the operator tensor. Prepared sizing appends the actual binary producer beside its existing full-logit graph, with a separately ledger-priced external packed-weight descriptor, giving a conservative union rather than assuming full logits dominate scratch.

Root's native integrated `ds41-check-vocab-batched` passed under GDB with assertions enabled: **20 cases** (q1–5 × bias off/on × candidate counts1024/4096), comparing IDs with independent original one-query operators and q2/q3 score planes bitwise. The original standalone proof remains a scan-only timing, not an end-to-end head timing. A once-per-width `graph_build=1` announcement proves topology construction only; normal qualification still needs successful execution and all performance gates.

### Independent source invariance review

The grouped target producer in `runtime/src/deepseek4/deepseek4_fused_verify.inc` consumes the same HC collapse and weighted RMS output. `ggml_cont(out_normed)` materializes its F32 columns; the previous producers viewed those same columns at `lane * nb[1]`. The backend's adjacent RMS_NORM→MUL fusion in `ggml-cuda.cu` checks the internal RMS consumer, so replacing consumers of the final weighted output does not change that reduction or introduce new arithmetic.

In `ds41-vocab.cu`, each grouped lane retains the original integer dot order, warp reduction and FP32 score-expression order. Query quantization, candidate selection, exact reranking and final ID selection remain independent per lane. The contiguous ID result preserves original column order; scratch planes are graph-owned and disjoint. The grouped path applies only to independent target q2/q3 columns, not conditional draft Markov depths. Any requested full-logit lane disables grouping, preserving `exact_lane_logits` and its ordinary fallback. No target commit, rollback, usage-journal or request-state owner changes were found.

This source review complements the twenty native operator cases above, including bitwise q2/q3 score-plane parity. It is **not** a frozen-full-target-trajectory OFF/ON A/B: no such additional model test was run. Different adaptive rosters and generated histories can still change proposal acceptance between normal qualifications; these results do not establish their cause or claim invariant end-to-end trajectories across independently evolving runs.
