# Pi-in-the-loop qualification — 14 November 2026

The unchanged `~/pi-agent-test.sh` completed its assigned code review through
DS41 and exited naturally with status **0**. Pi called `goal_complete`; its
summary was written to `/tmp/pi-goal-done`. The resulting `~/ds41-review.md`
is 725 lines / 37,481 bytes. This establishes end-to-end task completion,
including thinking output, tools, continued requests, prefix reuse, concurrent
auxiliary requests, and context growth. It does **not** establish satisfactory
latency for every auxiliary request or the earlier throughput targets.

## Evidence and scope

The tested source commit was `8e8bb5c9` on `feature/fast-serving`. One server
process remained live throughout this attempt, and no agent messages, prompts,
completion markers, or review contents were supplied by the monitoring agent.
The exact script launched Pi after server health became ready. The model wrote
and edited the review through its own tool calls. The wrapper recorded the real
subprocess exit; both Pi and the wrapper are now gone. DS41 remains healthy,
with zero active requests after cancellation of the remaining auxiliary work.

Raw evidence is retained in `state/qualification/pi-agent-loop/` (ignored by
Git): `attempt-11-launch.json`, `attempt-11-pi-agent-log.jsonl`,
`attempt-11-server.log`, `attempt-11-review.md`, `attempt-11-goal-done.txt`,
`attempt-11-results.json`, `attempt-11-final-metrics.json`, and
`attempt-11-precision.json`. Monitor records and detached GDB snapshots preserve
progress evidence during quiet buffered tool calls and growth boundaries.

The final review SHA-256 is
`2ffeb59070ec6e45831d7eeb2e5266cc0dd377bc93acdea7a406f01532010203`.
The review is model-generated analysis, not an independently validated defect
list; its findings require triage before implementation.

## Observed results

| Measurement | Result |
| --- | --- |
| Pi elapsed time, excluding server startup | 14,738.3 s (4 h 5 min 38 s) |
| Started / finished HTTP generations | 93 / 93 |
| Completed main-agent tool-call turns | 60 |
| Largest main-agent input prompt | 293,551 tokens |
| Main-agent per-request decode rate, median | 9.25 tokens/s |
| Main-agent per-request decode rate, range | 5.3–21.4 tokens/s |
| Request finishes | 87 tool calls, 3 token limits, 3 disconnects |
| Baseline expert demand waits, final cumulative count | 0 |
| Expert load failures / idle maintenance errors | 0 / 0 |
| Server swap in observed process snapshots | 0 |

Decode rates are request wall-time rates from the concurrent interactive run,
including contention and some resource waiting. They are neither an aggregate
throughput measure nor an isolated kernel benchmark. No 17/20 TPS decode or
750/1000 TPS prefill target is claimed. The review write alone generated 11,997
tokens and took 1,645.2 s including prefill; buffered tool arguments explain
long intervals without visible client deltas. Actual engine token positions
were checked during those intervals rather than treating silence as deadlock.

The expert telemetry observed 161,781,260 routed expert selections:
13,100,813 native FP4 (8.10%) and 148,680,447 compact IQ2/Q2 (91.90%). This is
selection-weighted telemetry across all observed work, not the proportion of
HTTP requests or the memory share. Native promotion/reclamation remained
active: final counters show 969 publications, 18.50 GB loaded and 15.15 GB
reclaimed cumulatively, with 178 hot versions / 3.35 GB still resident. These
are cumulative loads, not a memory footprint or measured bandwidth. The
baseline demand-wait count staying zero is evidence for this run, not a proof
that every foreground I/O path is nonblocking.

## Fixes exercised by this run

Earlier attempts reproduced starvation when fitting bulk work repeatedly
acquired new ownership before blocked workspace growth could be serviced.
The shared arbitration in `f74dd830` considers decoder and pending-bulk demands
at both normal scheduling and fresh-ownership boundaries. Existing owners
still drain. The regression fails against the old engine and passes with the
fix; related small GPU tests passed in approximately ten seconds. This run
successfully expanded workspace through 270,336, 278,528 and 294,912 history
entries while requests continued. This is live validation of the previously
failing handoffs, not a claim that the broader scheduler redesign is finished.

Attempt 10 also exposed an unclosed DSML write that was suppressed and then
reported as successful empty output. `8e8bb5c9` reports an explicit
`invalid_tool_call` failure for malformed tool output, preserving the separate
length/incomplete outcome for token-cap truncation. CPU tests cover a valid
write larger than 32 KB, incomplete DSML at EOS, the three streaming API formats
and token-cap cases. The installed Pi Responses adapter rejected the generated
failure fixture without exposing a partial executable call. Normal Responses
fixtures still pass. In this run, the full review write parsed and executed
successfully; token-limited auxiliary observations were reported as length and
Pi continued.

## Remaining limitations

Two auxiliary requests disconnected at approximately 901 s before their first
token: 45,411-token request `0011` and 97,335-token request `002c`. Their prefills
were progressing, but did not meet the client's deadline. Another auxiliary
request was cancelled when Pi completed. Thus successful task completion must
not be presented as a clean all-requests latency qualification. Cancellation
before the first token also currently logs elapsed prefill as decode time
(`prefill=0`); those cancelled-request phase fields are unsuitable for profiling.

Three auxiliary responses reached their 7,680-token effective output cap.
They were surfaced as length outcomes and the client continued. Long, sometimes
formulaic reasoning and repeated review checks also contributed substantially
to elapsed time. No inference-state defect was established from that behavior.

After `goal_complete`, Pi logged stale extension-context errors from
`pi-contemplator`/`pi-jtodo` and a persisted-entry-ID error during shutdown. They
did not prevent the completion marker or successful process exit. These are
client-side follow-up issues, distinct from a DS41 generation or process crash;
the full log preserves them. No client extension changes were made here.

Further work should use this recorded run to address deadline-sensitive prefill
service, correct cancellation timing, and triage the generated review. The
functional completion result is narrower than general production readiness.
