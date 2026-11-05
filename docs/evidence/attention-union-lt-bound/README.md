# Prepared optimistic union GEMM bound (not built/run)

Actual64K captures supply256 **fixed disjoint** neighboring-query pairs per512query window; all12 stream/source histograms remain separate. No sliding-group histogram or replicated2048query band is substituted. Source preparation validates payload sizes/hashes and records exact resident-owner bytes per case, including32MiB shared Lt workspace. Cases run serially so their owners do not coexist.

`bench/attention_union_lt_bound.cpp` uses F16 AB/F32 CD with F32 accumulation for QK and PV. Physical column-major descriptors transpose the semantic matrices without conversion: QK C[U,128]=KV[D,U]ᵀ Q[D,128]; PV C[D,128]=KV[D,U] P[U,128]. Each actual U64 bucket is one strided-batched call. Eight supported Lt heuristics are requested, first successful bounded-workspace candidate chosen, no timing/ALL sweep. The selected actual kernel must be traced later to distinguish matrix/scalar execution; a slow fallback is not a universal F16 ceiling.

Random diverse dyadic F16 Q/KV/P remain resident. Original-boundary probabilities are an **independent random F16 operand**, not actual softmax output. All outputs finite plus32 FP64 sampled dots/bucket precede timing. Five event intervals report medians for all QK buckets, all PV buckets and the entire set of both, including host submission gaps. Scores/output have separate owners. Full attention quality is not evaluated.

Everything excludes union building, gather, masks, softmax, probability scatter, Q/RoPE packing, production admission and model weights. Consequently even a fast result is only an optimistic compute bound, not an attention win. Library workspace and pointer ownership are diagnostic allocations, not proof of production13GiB fit.

Plan contains compile/GDB commands. **No build or GPU execution occurred while the real server capture was live.** Parent must release the window first; future execution uses shared flock and bounded normal GDB. Routine compiler/API fixes can follow only in that released window.
