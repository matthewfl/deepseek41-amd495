# Four streams with contexts up to 400,000 tokens

Qualification is in progress. The 64K single-stream benchmark in
[the benchmark report](benchmarks.md) does not establish these larger-context or
concurrent rates. No performance tuning is part of this investigation.

## Configuration and method

The manual launch uses the existing prepared official DeepSeek-V4.1-Flash-1017
artifacts and standard runtime defaults, changing `server.context` to `401408`
and `server.concurrency` to `4`. The initial screen used MTP and strict
speculative acceptance. A second launch disables MTP to retain the complete
expert baseline in RAM; the power profile remains balanced in both cases. The extra context space
allows output after a 400,000-token prompt. The machine was rebooted before the
measured run, clearing the previous swap occupancy.

Each stream has a different private prompt marker. The client sizes complete
prompts with the server tokenizer, releases four independent HTTP clients
together, saves complete responses and native token/timing accounting, and samples
server metrics, Linux memory pressure and swap counters. Request identities must
be distinct and each response must contain usage and terminate successfully.
This is a capacity and performance screen, not a general answer-quality test.

The current full-capacity test submits four fresh 400,000-token prompts,
requesting 128 output tokens each. A short-suffix continued run follows the cold
batch to examine decode overlap. Each completed assistant turn becomes part of
its own continuation. The client reports cached prefix tokens separately from
newly computed prompt tokens. Shorter responses must be disclosed rather than
treated as full-length throughput samples.

The preliminary 1,024-token smoke and bounded 32K/64K experiments are reported
separately below. The staged growth procedure was stopped after discovering that
restored prefixes force large new suffixes through token-wise gathered execution.
The user then allowed a long fresh prefill instead of the previous ten-minute
benchmark limit. No suffix-prefill optimization was introduced.

The client records per-stream native prefill/decode times, time to first token,
and wall time. Aggregate output divided by the whole batch wall time includes
prefill and scheduling; it is not a decode-only rate. Native per-stream decode
intervals overlap, so summing their durations does not yield aggregate GPU time.

## Execution limits found during qualification

The initial server admitted four short requests at the 401,408-token configured
capacity, but its gathered graph rejected all four before producing output.
Three internal checks still capped adaptive execution at 131,072 tokens. The
startup check also silently disabled bulk staging above that limit.

A shared bounded context policy now covers bulk staging and gathered upload/
execution up to 524,288 tokens. Allocation sizes continue to use actual context
and slot geometry and retain memory admission and checked upload-size arithmetic.
The CPU slot test covers 401,408, the upper boundary and rejected values. This
policy change enables qualification; the upper bound itself is not a claim that
524,288-token model inference has been tested.

Four admitted sequences are not automatically a fused four-stream speculative
batch. The current MTP scheduler advances each slot's bounded speculative round
in turn. This investigation records that limitation without changing scheduling
or introducing new kernels. The previously qualified two-slot fast preset is
conditional on that configuration; its measured TPS cannot be assumed for four
slots.

## Memory feasibility

At startup after reboot, MTP-on admitted 147.846 GiB of total weights but limited
baseline expert payload residency to about 138.1 GiB, below the 142.383 GiB full
payload. The short four-stream smoke consequently incurred repeated expert
reloads: one captured metrics sample recorded approximately 52.5 GB demand-loaded
and 140.2 seconds of accumulated demand wait. These waits are distinct from
Linux swap: swap use remained zero. The run was deliberately stopped after
confirming that bottleneck, rather than waiting for long contexts to time out.
One stream completed 64 outputs; the others received shutdown errors, so the
run did not qualify four-stream serving.

With MTP disabled, initial admission retains the full 142.383 GiB baseline
payload, reserves no draft weights, and estimates 180.976 GiB total required
against 184.353 GiB available. This is an existing configuration option, not a
new kernel or memory-policy optimization. The completed cold batch below verifies four full-size requests. Continued
four-way decode remains a separate qualification step.

## Results

The MTP-off 1,024-token smoke passed with four distinct complete responses and
64 output tokens per stream. The 32,768-token cold stage also passed: all four
streams returned 128 output tokens, with four admitted requests witnessed and
zero expert demand loads or process swap. The complete 32K batch took
342.074 seconds. Per-stream results are below; native prefill intervals include
scheduler waiting, and are not isolated kernel measurements.

| Stream | Prompt tokens | Output tokens | Prefill seconds | Decode tokens/s |
| --- | ---: | ---: | ---: | ---: |
| 0 | 32768 | 128 | 329.402 | 10.120 |
| 1 | 32768 | 128 | 155.537 | 6.652 |
| 2 | 32768 | 128 | 242.429 | 6.596 |
| 3 | 32768 | 128 | 68.738 | 6.580 |

The cold stage did not witness all four streams decoding together: earlier
responses finished while other prompts were still prefilling. A short-suffix
continued phase at the final context size is needed to examine that overlap.
In the attempted 64K growth stage, one stream missed the prefix cache and
successfully computed a fresh 65,536-token prompt, then returned 128 outputs.
Its prefill took 205.365 seconds and its reported decode rate was 4.007 tokens/s.
The other three restored 32,895-token prefixes but processed their large suffixes
in the token-wise path; the run was stopped rather than waiting for an unhelpful
result. It did not qualify all four 64K continuations.

The launcher now provisions two checkpoint slots per concurrent stream (eight
for four streams). Native parser bounds and workspace planning include the extra
retained owners. The added checkpoint reservation at this geometry is 21,610,496
bytes, and initial admission still retains the full baseline without MTP. Startup
workspace, MTP memory-plan, full four-by-400K slot bookkeeping and 24 launcher
configuration tests pass. The bookkeeping test populates distinct logical rows
and commits a decode step for each stream; it does not execute model kernels.

The fresh four-by-400K run with 8,192-row chunks failed at position 303,104:
a temporary graph reservation plus a further 669,413,376-byte allocation exceeded
the 22,406,545,408-byte mandatory workspace bank. The first request returned
`prefill_failed: std::bad_alloc` after 701.2 seconds, with no output. The remaining
identical attempts were stopped. Available RAM and swap were not the failure:
the bank enforced its admitted execution budget, with zero expert demand waits
and zero process swap recorded.

The adaptive stager was also ignoring the configured `--chunk` limit and using
its admitted 8,192-row ceiling. It now takes the smaller of those bounds. A
retry uses `server.chunk = 2048`, reducing temporary workspace rather than
increasing the bank or changing kernels. The first stream of that retry has completed a fresh 400,000-token prefill and
returned all 128 requested output tokens: 1,014.774 seconds prefill (394.176
prompt tokens/s) and 24.039 seconds decode (5.325 output tokens/s). Its prompt
accounting reports 400,000 newly computed tokens and zero cached tokens. The
other three requests were stopped after a fast cache-policy test showed that
the automatic quota would retain only three of the four long conversations.

The native prefix policy now distinguishes logical shared-pool views from
checkpoints that allocate new full-context payloads. The adaptive DS4.1 engine's
KV pool and bounded snapshot state already participate in physical admission;
its logical retention quota therefore covers the configured conversations
without applying a second available-RAM fraction. Other engines retain their
previous memory cap. A model-free fixture using the real prefix-cache policy
reproduced three retained conversations under the old quota and all four under
the admitted-view quota. Five focused CPU tests, including native CLI and memory
planning, pass.

### Completed four-stream cold batch

With the 2,048-row cap and shared-view quota fix, all four requests completed:
each computed 400,000 fresh prompt tokens, used zero cached tokens and returned
all 128 requested outputs. The cohort took approximately 69.1 minutes. All eight
checkpoint slots were retained, with no expert demand loads/waits or process swap.

| Stream | Fresh prompt tokens | Output tokens | Request prefill interval (s) | Sustained decode tokens/s |
| --- | ---: | ---: | ---: | ---: |
| 0 | 400000 | 128 | 2054.028 | 5.274 |
| 1 | 400000 | 128 | 3090.795 | 5.278 |
| 2 | 400000 | 128 | 4129.366 | 7.254 |
| 3 | 400000 | 128 | 1015.320 | 5.266 |

The request prefill interval includes waiting behind other prompts. Stream 3 ran
first and prefilling its prompt took 1,015.3 seconds, approximately 394 fresh
prompt tokens/s. These are sequential cold prefills with overlapping decode,
not four simultaneous decode measurements. Sustained decode excludes the first
output token produced by prefill: `(output_tokens - 1) / native_decode_seconds`.
The API's raw output/decode rate includes that first token and is slightly higher.

The subsequent four-way continuation failed the old numerical-upload bound,
as described below. A source-fixed process is repeating the cold batch before
retrying continuation; the earlier cold result alone does not qualify concurrent
decode at this size.

## Repeating the capacity test

Use a local configuration pointing to your existing checkpoint and adaptive
state directory. Set the following fields; keep the other normal setup settings:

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

Launch with `scripts/serve.sh --config /path/to/local.toml`. This is a manual
launch. The launcher provisions eight checkpoint slots; the native scheduler
sizes their logical retention quota while the allocator continues to enforce the
physically admitted KV and workspace bounds.

Submit the cold batch after the server is ready:

```sh
python3 tools/benchmark_concurrent.py --streams 4 \
  --context-tokens 400000 --output-tokens 128 --deadline 43200 \
  --output /path/to/results/cold-400k
```

The long deadline permits startup-independent cold prefill; it is a safety
bound, not an expectation that a stalled run should be left for twelve hours.
Monitor the server log and metrics for progress and errors. All four prompts
have distinct private markers and are independently sized by the server tokenizer.

After the cold batch passes, retain the same running process and submit short
continuations:

```sh
python3 tools/benchmark_concurrent.py --streams 4 \
  --context-tokens 400000 --output-tokens 256 --deadline 1800 \
  --continue-from /path/to/results/cold-400k \
  --continuation-text 'Continue these engineering notes in detail for at least 2000 words.' \
  --output /path/to/results/continued-400k
```

Check actual context/output counts, cached prefix hits and the
`saw_all_decoding` witness in the reports. Admission of four requests alone is
insufficient evidence of four active decoders. The client batch wall-time rate
includes any remaining suffix prefill and scheduling delays.

## Four-stream transport bound found after cold completion

All four independent cold requests completed 400,000 fresh prompt tokens and
128 outputs. The first continued cohort restored its prefixes but failed before
output because its packed numerical upload exceeded an old 64 MiB limit. The
source now permits a bounded 256 MiB transport, with the same physical workspace
admission. A fast CPU test covers representative four-stream long-history
gathers, the exact upper boundary, over-bound rejection and size overflow.

Live debugger attachment was denied by Linux ptrace policy. The original four
cold results are preserved; a new process under GDB is repeating cold prefill and
will then verify the actual four-stream continued decode with the source fix.
