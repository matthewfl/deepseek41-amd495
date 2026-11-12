# Four streams with 400,000-token contexts

**Verified:** four independent conversations each completed a fresh 400,000-token
prompt and then decoded together from their retained caches. The continued run
returned all 256 requested output tokens per stream at **10.264 tokens/s
aggregate**, approximately **2.567 tokens/s per stream**. All four were observed
actively decoding with no parked requests. Both phases recorded zero process
swap, zero host swap-page transfers and zero expert demand loads or waits.

This is a functional capacity qualification with measured throughput, not a
performance optimization project or a long-context answer-quality evaluation.
The test uses MTP **off** to fit the resident expert baseline. The existing
[64K MTP benchmark](benchmarks.md) uses a different configuration and workload;
its 17 tokens/s result must not be assumed for four 400K streams.

## Configuration and workload

The test ran on the AMD gfx1151 / advertised 192 GB unified-memory machine with
32 CPU threads. OS power policy remained **balanced**; chassis mode, clocks and
power limits were not changed. The native server ran under GDB for diagnostics;
no live binary patch was applied. Ordinary runtime timing logs were enabled,
but no GPU profiler was attached. Treat these as the measured capacity baseline,
not a claim about the fastest uninstrumented configuration.

| Setting | Value |
| --- | --- |
| Source checkpoint | Official DeepSeek-V4.1-Flash-1017, existing server-prepared artifacts |
| Target precision | Existing IQ2_XXS gate/up and Q2_K down baseline; standard nonexpert path |
| Vocabulary / history indexing | Binary vocabulary shortlist + BF16 rerank / exact indexer |
| MTP | Disabled |
| Configured context limit | 401,408 tokens per stream |
| Fresh prompt size | 400,000 tokens per stream |
| Concurrent request slots | 4 |
| Prefix checkpoint slots | 8, provisioned by the launcher |
| Prefill chunk ceiling | 2,048 tokens |
| Disk prefix cache | Off; continued state retained in memory |

Here **400K means 400,000 tokens**, not 409,600. The configured limit leaves room
for outputs. The test reuses the existing quantized target; it does not compare
against full-checkpoint numerical inference.

Four HTTP clients start together. Each has a different engineering-notebook
marker near the beginning of its prompt; a repeated engineering corpus is sized
with the serving tokenizer to exactly 400,000 tokens. All responses have distinct
IDs, contain their own marker, terminate successfully with usage accounting and
return the entire requested output budget. This synthetic repeated workload tests
capacity and state isolation, not retrieval quality over diverse 400K documents.

The second phase sends the previous assistant output back in each conversation
with a short request to continue the notes. It retains the same server process,
weights and caches. Metrics and Linux memory/swap counters are sampled once per
second. The qualification receipt (archived: `docs/evidence/context400k/qualification.json`)
records source/binary hashes, executor settings, response hashes and telemetry
summaries; the CSV (archived: `docs/evidence/context400k/streams.csv`) contains per-stream timing.

## Cold prefill and initial output

Each stream computed **400,000 fresh tokens**, restored **zero cached tokens**
and returned **128 outputs**. Bulk cold prefill is serialized; earlier responses
decode while later prompts prefill. Four requests being admitted therefore does
not mean four simultaneous cold-prefill kernels or four active decoders.

| Stream | Request prefill interval (s) | Native decode interval (s) | Sustained decode tokens/s |
| --- | ---: | ---: | ---: |
| 0 | 4073.896 | 17.4752 | 7.267 |
| 1 | 2025.402 | 23.8913 | 5.316 |
| 2 | 3049.542 | 23.8928 | 5.315 |
| 3 | 998.480 | 23.9036 | 5.313 |

The request prefill interval **includes scheduler waiting**. Stream 3 ran first:
its 998.480-second prefill corresponds to **400.609 fresh tokens/s**. Dividing
400,000 by the later queued intervals would understate actual prefill execution
speed. Across the full cohort, 1.6 million fresh tokens reached first output in
4,074.012 seconds: **392.733 prompt tokens/s**, including intervening decoding
and scheduling. This is a cohort completion rate, not isolated kernel throughput.

The full cold cohort took **4,091.501 seconds (68.19 minutes)**. Stream 0 decoded
last with no competing prefill and was faster than the earlier responses.
No four-active-decoder sample occurred during this phase; the continuation below
provides that evidence instead.

## Four-way continued decode

Every continuation had **400,146 prompt tokens**: **400,127 cached + 19 fresh**.
Every stream returned **256 outputs**. Native timing excludes the output token
produced by prefill, leaving 255 subsequent outputs per stream.

| Stream | Cached tokens | Fresh tokens | First-output latency (s) | Native decode interval (s) | Sustained decode tokens/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 | 400127 | 19 | 7.748 | 99.3256 | 2.5673 |
| 1 | 400127 | 19 | 7.748 | 99.3531 | 2.5666 |
| 2 | 400127 | 19 | 7.748 | 99.3398 | 2.5669 |
| 3 | 400127 | 19 | 7.747 | 99.3669 | 2.5662 |

The shared post-first-output window was **99.3809 seconds**, giving
**1,020 / 99.3809 = 10.2635 aggregate sustained tokens/s**. The whole HTTP batch,
including the short-suffix prefill, took **107.1289 seconds**. Dividing all 1,024
outputs by that wall time gives **9.559 aggregate tokens/s**; this includes
first-output latency and is a different metric.

There were **99 telemetry samples** with four active requests, decode phase and
zero parked requests, spanning **98.278 seconds**. The native log independently
records **255 decode rounds with four token rows each**. Their rounded logged
wall times sum to 99.299 seconds, consistent with the HTTP measurement. This
proves the continued target path batches the four streams; it does not imply
that every operator is fused or that host work is absent.

Sustained per-stream rates use `(outputs - 1) / native_decode_seconds` throughout.
Raw API `decode_tokens_per_s` includes the prefill-produced first token and is
slightly higher. Overlapping per-stream decode intervals must not be added as
if they were sequential GPU time. The aggregate uses one shared monotonic-clock
window. No EOS-shortened or incomplete case was discarded.

## Memory and practical limits

The cold phase sampled at least **13.81 GiB** host `MemAvailable`; continuation
sampled at least **9.21 GiB**. These are OS available-memory observations, not
unused allocations inside the admitted workspace. Both phases had zero process
swap, unchanged host `pswpin`/`pswpout`, and zero expert demand-loaded bytes or
accumulated demand wait. Engram remains disk-backed and still performs normal
reads; zero expert demand loads does not mean zero NVMe traffic.

MTP-on at this geometry left only about 138.1 GiB for the 142.383 GiB full expert
baseline. A preliminary short smoke accumulated roughly 52.5 GB of demand reads
and 140.2 seconds of expert wait, so it was stopped. Disabling MTP retained the
full baseline within the admitted budget. **Four 400K streams with MTP are not
qualified**, and restoring MTP is not expected to be free at this memory size.
Normal adaptive residency policy remains enabled; the benchmark does not prove
behavior under competing host workloads or extreme memory pressure.

The server returned healthy and idle after all eight requests. The result
qualifies this configuration and workload, including in-memory continuation;
it is not a guarantee for arbitrary prompts, longer contexts, endless turns or
throughput targets. Large uncached suffixes on restored conversations still use
the existing token-wise path and can be slow. No optimization was attempted.

## Functional fixes needed to run the test

These changes address capacity and accounting; no numerical GPU kernel was
optimized during qualification.

- **Context guards:** three adaptive checks still rejected contexts above
  131,072 tokens. A shared bounded policy now admits up to 524,288 with checked
  sizes and physical admission preserved. Only the sizes actually tested here
  are qualified; the policy ceiling is not an inference benchmark.
- **Retained checkpoints:** the launcher provisions two checkpoint slots per
  stream (eight for four streams), and native parser/workspace planning agree.
- **Configured chunk size:** the adaptive stager ignored `--chunk` and used an
  8,192-row ceiling. That run exhausted its mandatory workspace at position
  303,104. Honoring the configured 2,048-row cap lets full prefills complete.
- **Shared-pool cache quota:** the old available-RAM fraction double-counted
  physically admitted KV views and retained only three long conversations. The
  adaptive engine now budgets logical shared views without that second cap;
  other engines retain their prior physical-memory cap. The allocator still
  enforces the admitted KV/workspace bounds.
- **Numerical upload bound:** the first completed cold cohort's continuation
  exceeded an old 64 MiB transport guard. A bounded 256 MiB limit accommodates
  four long-history gathers with overflow and physical-admission checks intact.
  The final cold and continued runs both used the rebuilt source fix.

A model-free CPU fixture covers representative long-history upload sizes, exact
boundary, over-bound rejection and arithmetic overflow. Other fixtures cover
context policy, four-by-400K slot bookkeeping, checkpoint retention, CLI bounds
and launch configuration. The final CPU regression suite passed **97/97 tests**
in 37.53 seconds. These support the fixes; the full-model HTTP runs establish
actual serving capacity.

## Reproduce

Follow [setup](setup.md), then use a local config pointing to the existing official
checkpoint and adaptive state. Keep the normal setup fields and set:

```toml
[model]
mtp = false
checkpoint = "/path/to/DeepSeek-V4.1-Flash-1017"

[server]
context = 401408
chunk = 2048
threads = 32
concurrency = 4
```

Launch manually with `scripts/serve.sh --config /path/to/local.toml`. Eight prefix
checkpoint slots are automatic. Once healthy, submit the cold batch:

```sh
python3 tools/benchmark_concurrent.py --streams 4 \
  --context-tokens 400000 --output-tokens 128 --deadline 43200 \
  --output /path/to/results/cold-400k
```

The long deadline is a safety bound, not permission to leave a stalled run for
twelve hours. Check source-chunk positions and error/memory metrics for progress.
After the cold batch passes, keep the same process running and submit:

```sh
python3 tools/benchmark_concurrent.py --streams 4 \
  --context-tokens 400000 --output-tokens 256 --deadline 1800 \
  --continue-from /path/to/results/cold-400k \
  --continuation-text 'Continue these engineering notes in detail for at least 2000 words.' \
  --output /path/to/results/continued-400k
```

Inspect complete output counts, distinct response IDs, cached/fresh accounting,
`saw_all_decoding`, parked requests and native four-row rounds. The client's
`accepted` admission/completion result alone is weaker than all these checks.
On the test host, full prompts, responses, logs and telemetry are retained under
`/home/llm-server/ds41-benchmarks/context400k-four-streams/`, with the final run
named `cold-400000-upload256` and `continued-400k-upload256`.
