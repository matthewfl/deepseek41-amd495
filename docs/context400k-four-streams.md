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

A short 1,024-token smoke test precedes context growth. To retain the ten-minute
limit per benchmark, all four conversations then grow through 32,768-token
increments to 393,216, followed by 400,000 tokens. Each completed assistant turn
becomes part of its own continuation. Every stage reports cached prefix tokens
separately from newly computed prompt tokens. These are growing-context results,
not measurements of four cold 400K prefills. Every stage requests 128 output
tokens; shorter responses must be disclosed rather than treated as full-length
throughput samples. A failing stage stops the sequence.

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
new kernel or memory-policy optimization. Whether it actually handles four
400K conversations still requires the model run below.

## Results

Pending the four-stream smoke and growing-context runs. Configuration acceptance,
component tests and successful startup alone do not establish the requested
400K four-stream inference capacity.
