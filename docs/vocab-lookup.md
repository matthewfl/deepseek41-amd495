# Binary vocabulary lookup

The main DeepSeek V4.1 output head maps a 5,120-element hidden vector to
129,280 vocabulary scores. Reading its original BF16 matrix requires about
1.324 GB per independent projection. For greedy target verification, the
engine can instead scan a packed binary approximation, select 1,024 candidate
rows without sorting the vocabulary, and evaluate those rows against the
original BF16 weights. The result is a token ID, not an approximate probability
distribution.

`[model].vocab_lookup = "binary"` selects this path; `"exact"` retains the full
projection. The native spelling is `LUCE_DS41_VOCAB=binary|exact`. Binary is
approximate: BF16 reranking is exact for the selected rows, but an omitted
winner cannot be recovered. The 1,024-row shortlist is deliberately larger
than the 512-row shortlist that recovered all winners in the initial lab
samples. There is no claim of guaranteed recall on future streams.

## Ownership and execution

`runtime/src/deepseek4/deepseek4_vocab.cpp` owns the model-lifetime packed
matrix. It prepares it directly from the already loaded BF16 output head at
startup; no lab artifact, Python package, or external prequantization script is
needed. Every row stores 160 little-endian uint32 sign words; its scale is the
mean absolute BF16 weight. All sign words are contiguous, followed by one FP32
scale per row. The complete copy occupies 83,256,320 bytes. Original BF16
weights remain resident for reranking. Exact mode allocates no binary copy.
The startup packing node is frozen into a constant leaf after preparation,
so inference never repeats quantization.

`runtime/deps/llama.cpp/ggml/src/ggml-cuda/ds41-vocab.cu` implements the native
GGML packing and lookup operations. A query is symmetrically quantized to INT8
with an absmax scale. The scan uses AMD four-element integer dot instructions
to accumulate 0/1 sign bytes, then applies the correction
`2 * dot(signs, query) - sum(query)`. Four radix-histogram passes identify the
shortlist cutoff and compact unsorted candidate IDs. Gathered BF16 row products
use the original FP32 query and FP32 accumulation, followed by a GPU argmax.
Only the final token ID needs downloading.

All intermediate buffers are part of the GGML operation's graph-owned backing
storage, visible to graph allocation sizing. There is no per-token heap
allocation, disk access, CPU shortlist construction, or GPU-to-CPU shortlist
transfer. All kernels use the backend's own stream, and fixed addresses support
native graph capture and replay. A single operator supports multiple contiguous
query columns, reusing scratch sequentially. The serving graph can also build
separate lane operators where some lanes need exact logits.

## Full-logit consumers stay exact

The optimization applies only to target lanes that request a greedy ID. Greedy
paged MTP now passes an explicit ID-only request through the target-round API;
it no longer requests full logits for every lane unnecessarily. A
lane requesting full logits retains the original full BF16 projection. In a
paged speculative round, the graph may use binary lookup for intermediate
verification lanes and exact projection for a final lane whose logits must be
saved for a snapshot or continued request. These exact lanes keep their own
real full-logit tensors. No sparse or fabricated vector is returned to a
sampler, probability-based speculative verifier, quality diagnostic, or prefix
cache. The existing adaptive bulk HTTP profile currently rejects stochastic
sampling, penalties and constraints at admission. The exact full-logit graph
path is preserved for supported internal consumers; this change does not add
HTTP sampling support. The full-logit request mask and approximation choice are included in
the graph cache key, so a cached approximate graph cannot satisfy a later
full-logit request accidentally.

The DSpark drafter's auxiliary 256-dimensional Markov correction and its own
combined vocabulary scoring remain unchanged. The target 5,120-dimensional
head has no such additive correction. Autoregressive paths that retain full
logits also remain exact. Unsupported head types or backends preserve exact
lookup. Startup and periodic `[ds41-vocab]` messages identify the selected mode,
packed storage, and actual approximate/exact output lane counts; those counters
are updated after each forward call, including native graph replay.

## Qualification

The native benchmark builds with `DS41_BUILD_BENCHMARKS=ON`:

```sh
cmake --build build/server --target ds41-bench-binary-vocab -j32
flock ~/.cache/ds41-gpu.lock build/server/ds41-bench-binary-vocab
```

Without arguments it creates synthetic exactly binary BF16 rows and distinct
queries, validates startup packing against the CPU, and exercises changing
inputs on stable one-, two-, and three-lane graphs. It also accepts three paths:
original BF16 head, raw FP32 hidden queries, and raw int32 reference winners.
For the initial 551 captured hidden vectors, the native implementation recovered
551/551 winners at one lane and all 552 evaluated lanes in each two-/three-lane
run (the final batch wraps around). Median complete head latency was 0.678 ms
for one lane, 1.445 ms for two, and 2.181 ms for three, including graph dispatch
and final ID readback. One-lane p99 was 0.714 ms. The earlier exact full-head
control was approximately 5.4 ms. These are vocabulary-head measurements, not
whole-model decoding throughput or broad model-quality validation.

`ds41-binary-vocab` checks the public graph contract: returned tensors contain
only typed int32 IDs, retain the original BF16 source, and expose their scratch
storage to capacity sizing. Full-model serving qualification is a separate
step because it must verify the actual greedy and full-logit consumer paths.

## Manual HTTP integration qualification

After building the server, run this explicitly; it does not install a service:

```sh
python3 tools/qualify_vocab.py --config config/local.toml
```

The runner acquires the shared GPU lock, starts the server under gdb on port
8145, and overrides its test configuration to 4,096 context tokens, two
concurrent streams, MTP and binary lookup. It requires startup evidence for the
nonzero memory reservation and the packed copy. After readiness, all requests
share one ten-minute deadline: a 16-token greedy MTP request, immediate
continuation with reused KV, a temperature-0.7/repetition-penalty-1.1 request
that must receive the existing admission rejection without any vocabulary
execution, another greedy request proving binary lookup resumes, and two
simultaneous greedy eight-token requests. It requires the first request's
binary lane count to exceed its prefilled token count, proving binary lookup
ran during decode rather than only prompt prefill. Test-only
`LUCE_DS41_VOCAB_AUDIT=1` emits actual forward lane counts so request-local
binary/exact deltas are observable; ordinary serving keeps sparse counters.

Results, executable/library hashes, effective configuration, request bodies and
responses, counters, metrics and the gdb log are saved below
`~/.cache/ds41-runs/vocab-integration/`. Existing results are preserved; use
another `--output` directory for a new run. The runner stops its server with
SIGTERM and treats an unclean shutdown as failure. This is short-context
functional qualification, not a long-context performance measurement.

## Recorded integration result (2026-10-22)

The rerun at commit `2bacea3` passed all six request cases and clean gdb shutdown.
The first greedy request evaluated 26 prompt tokens and recorded 43 binary
lanes, proving use during MTP decode as well as prefill. Continuation reused
41 cached tokens and recorded another 33 binary lanes. Two simultaneous greedy
requests completed. The sampled/penalized request received the existing
admission rejection without executing any vocabulary lanes; this run does
**not** demonstrate sampled HTTP serving or an accepted exact sampling path.
No exact lanes were observed in these accepted greedy request cases.

The initial integration run revealed that the paged MTP adapter requested full
logits for every verification lane, so its binary activity was prefill-only.
The adapter now propagates whether its caller actually requests logits;
ID-only verification can use binary lookup, while full-logit callers preserve
exact projection. This is covered by the rerun's decode-specific assertion.

Small retained evidence: native head benchmark (archived: `docs/measurements/vocab-native-20261022.json`)
and HTTP integration (archived: `docs/measurements/vocab-http-20261022.json`). Full HTTP receipts
and gdb logs remain at `~/.cache/ds41-runs/vocab-integration-r2/`. This qualification
uses short context; no updated 64K throughput or broad quality claim is made.
