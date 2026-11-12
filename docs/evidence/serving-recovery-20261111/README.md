# Real-client regression: current findings

This is a **failing investigation**, not a serving/performance qualification.

The test in `tools/qualify_pi.py` drives the installed pi client through three
coding prompts in one persistent session. It requires actual tool execution,
independent function checks, passing discovered tests, a per-prompt deadline,
and at least 17 decode tokens/s per turn. See [test instructions](../../pi-acceptance.md).

## Findings so far

The user's unchanged service configuration is four slots, 460800 maximum tokens,
2048 requested chunk size, images and MTP enabled. The original launch profile
silently omitted target replay/pool flags outside a few benchmark geometries.
Native workspace admission also recognized a few particular geometries. This
left bulk prompt staging unavailable and processed pi's roughly 5800-token
system/tool prompt one token at a time.

The current changes derive workspace from the actual supported geometry,
enable target execution settings independently of speculative policy, and fail
startup explicitly if dense adaptive serving cannot stage bulk prompts. Shape
limits and overflow checks remain; the unrelated fixed 256MiB numeric-upload
ceiling was removed because physical owners admit the calculated byte count.

These changes **do not yet fix usable performance** for the real configuration.
Startup chooses the smallest existing image-capable prefill tier (1280 rows),
with 29053145088 bytes of execution allowance and 35403026432 bytes of total
workspace capacity. That leaves only 123.898GiB resident capacity for a
142.383GiB compact expert baseline. The missing expert groups require disk reads.
The first 1280-row chunk took approximately 116 seconds. The first pi coding
prompt timed out after 300 seconds without a generated token or tool call.
The server logged client cancellation after 301.2 seconds. `pi-coding-1/report.json`
correctly records failure. No decode TPS can be claimed from this run.

The completion log incorrectly accounts cancellation during unfinished prefill
as decode time (`prefill=0`, `decode=301.2`). This run must not be interpreted as
a measured steady-state decode result. The integration test rejects failed or
cancelled completion records.

## Remaining work

The memory policy must preserve useful expert residency for ordinary small
requests without reserving all long-context staging demand as if it were active.
Any change must still admit the actual workspace before materialization, respect
host pressure, retain the configured maximum context, and preserve whole-image
processing requirements. Removing memory guards or reducing the user's context
is not a fix. Retest the actual pi workflow, including tool-result continuations,
then run the randomized request/configuration checks. The current test is red;
no completion notification has been sent.

Fast checks passed: eight pi-harness unit tests, thirty launcher configuration
tests (including 200 seeded configurations), the numeric-upload, startup-workspace
and image-startup-tier native tests, and the broader Python qualifier tests.
The fast checks prove harness/shape behavior, not real-model serving success.
