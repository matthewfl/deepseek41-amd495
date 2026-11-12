# Benchmarks

## Qualified four-sequence 64K suite

The qualified configuration used native B2 DSpark proposals, paired adaptive/confidence qcap3, strict greedy acceptance ratio1, exact indexing, binary vocabulary shortlist/BF16 reranking, admitted HIP replay and normal expert publication. It ran on the gfx1151 / 192 GB unified-memory system with 32 CPU threads, two configured slots and one active request. OS power policy remained balanced; no power or clock setting was changed.

Four corpora and final tasks were selected before testing: systems engineering, code/API review, lake ecology and practical library planning. Each context repeats its topic corpus to exactly 65,536 tokens using the serving tokenizer and chat template. Each request completed 256 outputs. No short, EOS, incomplete or slower case was omitted.

| Sequence | Full prefill tokens/s | Sustained decode tokens/s |
| --- | ---: | ---: |
| Systems | 514.904787 | 16.678767 |
| Code | 503.014896 | 19.174807 |
| Science | 504.498346 | 16.101331 |
| Practical | 503.126886 | 16.463509 |
| **Pooled** | **506.338307** | **17.024515** |
| Lowest individual prefill | **503.014896** | — |

Decode excludes the first token supplied by prefill. The authoritative formula is **1,020 subsequent outputs / 59.9136 summed native decode seconds**. It is a pooled, time-weighted rate, not the arithmetic mean of individual rates. That separately reported arithmetic mean is 17.104603 tokens/s. Prefill pools 262,144 tokens / 517.725 seconds; every individual prefill also exceeds 500 tokens/s.

A separate KV-reusing follow-up was checked but excluded from these aggregates. Fresh-prefill and follow-up decode are both measured after prefill; different speculative acceptance and width mixes can change outputs per round independently of round latency. They are not measurements of first-token latency.

The 17 tokens/s margin is just **0.14%**. This is one reproducible workload suite, not a broad throughput or quality guarantee. It does not establish the same rates under concurrent traffic. Full details, binary hashes, per-request clock joins, widths, publication and resource counters are in the independent audit (archived: `docs/performance/blockwalk-diverse64k-qualified-evidence.md`) and its adjacent JSON.

## Four concurrent 400K conversations

A separate MTP-off capacity run completed four fresh 400,000-token prompts with
128 outputs each, followed by four simultaneous cache-reusing continuations with
256 outputs each. Continued aggregate sustained decode was **10.2635 tokens/s**,
about **2.567 tokens/s per stream**; all four active decoders were witnessed.
Cold prefill was serialized: the first prompt measured **400.609 tokens/s**, and
the full cold cohort took **68.19 minutes**. No swap or expert demand loads/waits
were recorded. This used 2,048-token chunks, eight checkpoint slots and unchanged
balanced power policy. MTP was disabled to keep the full expert baseline resident.
See [method, per-stream tables and evidence](context400k-four-streams.md).

## Precision and quality

The runtime prepares a quantized target baseline: IQ2_XXS gate/up and Q2_K down experts, with optional better native expert versions. Supported nonexpert BF16 values and FP8 codes/scales retain their source semantics. Exact static norm widening and map/scan optimizations are checked against their original arithmetic.

The qualified vocabulary path is approximate: a binary scan selects 1,024 candidates and original BF16 weights rerank them. An omitted winner cannot be recovered. Captured-reference checks support this configuration but do not prove recall on arbitrary future prompts. Full-logit consumers keep the full projection. Exact history indexing is the qualified default.

Strict speculative acceptance does not deliberately accept a lower-ranked target token. It verifies proposals against this configured target path; it is not proof of equivalence to a full-precision checkpoint or an exhaustive BF16 vocabulary projection. A shorter proposal block changes draft computation, while target verification and commit/rollback rules remain intact. See [optimizations](optimizations.md) for implementation boundaries.

Normal expert loading/publication stayed enabled. The audit observed 81 publications, zero process swap, no load failures and clean shutdown. Snapshot residency bytes are not a global allocation high-water measurement. The serving model is adaptive, so differing rosters and acceptance trajectories prevent attributing whole-run changes to one kernel.

## Run a throughput check

With the manually launched server already ready:

```sh
python3 tools/benchmark.py --url http://127.0.0.1:8142 \
  --context-tokens 65536 --output-tokens 256 \
  --output state/benchmark-64k.json
```

This bounded client uses the native tokenizer and streaming usage. Read completeness, actual prompt count, cached-token count, prefill time and post-prefill output count together. A cache hit does not qualify a fresh prefill result. Generated text and request messages are retained in the JSON.

For a real KV-reusing conversation check:

```sh
python3 tools/benchmark.py --url http://127.0.0.1:8142 \
  --context-tokens 65536 --output-tokens 128 \
  --continue-from state/benchmark-64k.json \
  --output state/benchmark-followup.json
```

The developer qualification harness supports the fixed suite via `tools/qualify_speculation.py --suite diverse64k`. It owns server startup/shutdown and the GPU lock, records provenance and rejects instrumentation combinations for this suite. Stop another server before using it. Its private optimization selectors are experimental controls, not extra public server settings.

CPU checks, GPU correctness fixtures, operator microbenchmarks and end-to-end HTTP measurements answer different questions. GPU fixtures run only when explicitly enabled; a skip is not a pass. SDK/perf-instrumented diagnostics are excluded from headline qualification. Historical component tables are not a fresh decomposition of this result. [Performance analysis](performance-750-20-analysis.md).
