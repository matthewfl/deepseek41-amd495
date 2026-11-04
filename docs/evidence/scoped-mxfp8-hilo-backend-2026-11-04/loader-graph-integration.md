# Default-off loader/typed-graph integration

The loader now binds canonical layer fields immediately after successful
TensorFileReader completion and backend synchronization. Before closing the
original read-only mmap, it scans only unmodified fully uploaded MXFP8
allocations whose tensor identity equals a layer's attn_q_b, attn_output_b,
ffn_down_shexp, or engram_wkv. Norm mirrors, slices, dense splits, VMM projections
and omitted uploads are excluded. Invalid payloads receive no receipt and retain
native dispatch. No expanded weight/activation cache is created.

Weights retains a model-lifetime opaque owner nonce and immutable receipts.
They retire after graph release and before device buffers. This nonce identifies
this canonical model lifetime; it does not independently own GPU allocations.
The model owns the roster and must not export receipts beyond that lifetime.

`admitted_cohort_mxfp8_hilo` defaults false and the loader explicitly leaves it
false. No configuration/environment flag enables it. Future enablement requires
model-level logits/quality validation AND complete native-fallback/HILO-union
startup allocation proof. Numerical payload receipts do not grant allocation
authority. Metadata-only PreparedModelDescriptors carry no uploaded-payload
receipts; this integration does not fabricate them or widen their sizing policy.

When explicitly admitted in future, a validated typed cohort passes eligibility
to these existing production graph sites:

- q_b: whole canonical tensor in build_mla_qkv_projection, before its8+4 split.
- output_b: whole canonical tensor after grouped-A output is made contiguous,
  before its8+4 split. Grouped A remains on its current path.
- shared down: build_shared_ffn called by typed adaptive/hash bindings. Fullq12
  ordinary routed cohorts reach it atq12. Hash-routed verification still builds
  q1 FFN calls, so those cannot use this candidate and remain native.
- Engram: canonical whole projection passed as kv_pre only when no scheduled
  projection parts exist. Scheduled sliced/partial Engram projections remain
  native and are not claimed as coverage.

The helper first requires typed-cohort eligibility, explicit admission, q12
contiguous F32 input, and an exact tensor/owner/role receipt match. It constructs
one tagged MUL_MAT only after these checks; null falls back to the original
partitioner. Other roles/widths and ordinary/draft/prefill graphs are unchanged.
Cohort graph cache keys include admission and model-roster identity, preventing
reuse of a previously native graph when future admission changes.

CPU checks: check_mxfp8_hilo_receipt.cpp now covers the actual constructor
helper's tagged q12 success and default-off/non-cohort/q8/wrong-role/empty-roster
rejection in addition to receipt mutation and lifetime cases. Linked against
libggml-base only; no backend initialization or GPU calls.

Production configured C++ flags were extracted from build/server Ninja commands
and applied to the isolated loader.cpp and graph.cpp with `-fsyntax-only`; both
passed. No full model load, GPU test, installed library rebuild or default enable
was performed. Root's running snapshot remained untouched.

Explicit experimental opt-in is now available without changing the default:
`[model] cohort_mxfp8_hilo = "experimental_q12_hilo"` with `mtp=true` and
`[server] concurrency=4`, or native CLI `--ds41-cohort-hilo experimental_q12_hilo`
with `--max-concurrency 4 --draft PATH`. `native_only` remains the default.
Requested experimental mode fails startup unless exact gfx1151, q12 allocation
union and matching canonical receipt coverage all pass. Startup logs and serving
metrics report policy/effective admission and `experimental_unvalidated` quality.
Small projection evidence supports this controlled A/B; full-model logits,
near-tie routing/topK decisions and speculative acceptance remain unvalidated.
