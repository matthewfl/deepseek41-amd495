# Concurrent Pi agents: prefill delay and missing thinking

A real main-agent/background-agent session exposed gaps in the November 12
serving acceptance workload. The earlier client matrix used much shorter
prompts, and the coding acceptance ran one client at a time. Those checks did
not establish good performance for two simultaneous 26k–28k coding prompts.

## Observed behavior

The running server received a cold 26,269-token background prompt and a
28,484-token prompt with 9,031 cached tokens. Both used bulk prefill, but with
only 128 rows per chunk. Both reported approximately 424 seconds of prefill
latency, including queueing. Decode rates were 12.6 and 9.6 tokens/s respectively
while sharing the server. These are observations of the old process, not
post-fix performance measurements.

Three problems were identified:

1. **A permanent reduction in bulk size.** Idle workspace handling interpreted
   zero additional reservation headroom as pressure and reduced rows from
   1,280 to 512 and then 128. Reservation-only pressure is not actual host
   pressure. Subsequent history growth explicitly preserved the smaller row
   limit; even new large prompts never reconsidered larger batches.
2. **A completed prompt could wait behind another prompt.** Bulk staging
   computes the prefix, then the final prompt row produces logits. The phase
   handoff considered existing decoders but omitted this ready final row.
   Consequently, one prompt could finish bulk work and still wait for the
   other prompt's entire bulk pass before producing its first token.
3. **Responses thinking was discarded.** Pi's local model uses
   `openai-responses` with reasoning enabled. The server accumulated reasoning
   but its Responses reasoning-emission branch was empty. Generation could
   spend time thinking without sending Pi visible thinking events.

## Changes

Idle row reductions now require a fresh actual-pressure signal, using the same
kernel-pressure policy as checkpoint reclamation. At the beginning of each new
bulk pass, the runtime reconsiders larger previously admitted row classes,
using current headroom, reclaimable optional experts, and cached allocation
proofs. It retains smaller classes when larger ones cannot fit. It preserves
baseline expert residency, model precision, the configured chunk ceiling, and
ordinary decode-only growth behavior. Startup prewarming includes the actual
configured chunk ceiling.

Phase handoff now includes completed staged prompts whose final row is ready.
This permits their first token and subsequent decoding while another prompt
remains in bulk staging. Packed cohorts retain their separate ownership guard.

Responses streams now open a reasoning item and summary part before emitting
incremental reasoning deltas. Terminal events close the same item, and the
completed response retains its text. Non-streaming Responses return the same
reasoning item shape. Function-call output indices account for that item.

## Validation and deployment status

The native server builds. All 125 CPU checks in `scripts/check.sh` pass, as do
the focused SSE and model-free HTTP lifecycle checks. New regressions cover
recovering from reduced row classes, honoring chunk limits, yielding a ready
prompt tail before a decoder exists, and incremental Responses reasoning.

A generated model-free stream was also consumed by the **installed Pi 1.5.2
Responses parser**: it produced `thinking_delta`, `thinking_end`, and the
expected answer. This tests the actual client parser without adding an
inference request to the active server:

```sh
build/server/ds41-sse-incremental --responses-fixture > /tmp/ds41-thinking.sse
node tests/integration/check_pi_responses_stream.mjs /tmp/ds41-thinking.sse \
  /path/to/pi-ai/dist/api/openai-responses-shared.js
```

The fixes are deployed in the manually started `ds41-server` service. The
first live run exposed a further idle-to-active admission problem: a preferred
larger profile repeatedly waited on optional memory that had not actually been
released. A debugger capture confirmed the retry inside
`prepare_workspace_materialization`. Graph owners now retire at that boundary,
and a preferred text profile whose materialization still fails for two seconds
is replaced by the next explicitly sized row class. This does not change
precision or allow the resident baseline to be evicted. The retry limit is
local to that transition; subsequent bulk requests reconsider larger profiles.

The reproducible live suite is:

```sh
scripts/check-agent-prefill.sh state/qualification/NEW_RUN_DIRECTORY
```

Run it against an otherwise idle server. It performs three phases in order:

1. Two independent cold coding prompts of about 6k and 26k tokens, with
   Responses thinking enabled.
2. A seeded prefix followed by two simultaneous RAM-prefix continuations.
3. An idle interval followed by two independent cold prompts of about 26k and
   28k tokens, exercising workspace shrinking, idle maintenance and reactivation.

Each generated-request pair must produce incremental thinking and visible
answers, sustain at least 100 newly prefilled tokens/s per request (including
prefill queueing), avoid payload gaps above five seconds, and show actual
output while its peer is still in measured prefill. Both requests must have
been observed active together. Heartbeats and merely opening an output item
are not generation progress. The ordinary CPU suite tests that regressions
in the checker fail; native execution remains an explicit opt-in GPU check.

The complete suite **passed on the deployed server**, without restarts or
cache clearing between phases. It used the normal four-slot, 460,800-token
configuration and the existing hardware power mode. Every generated-request
pair was observed active concurrently, with incremental thinking and a visible
answer from each request.

| Phase / request | Prompt tokens | First payload | Effective prefill tokens/s | Longest payload gap | Decode tokens/s |
|---|---:|---:|---:|---:|---:|
| Fresh pair A | 6,195 | 18.08 s | 346.4 | 0.461 s | 9.6 |
| Fresh pair B | 26,674 | 121.14 s | 220.3 | 0.194 s | 15.5 |
| After idle A | 26,675 | 86.78 s | 308.1 | 0.436 s | 9.5 |
| After idle B | 28,723 | 196.36 s | 146.3 | 0.193 s | 16.3 |

Effective prefill throughput includes waiting behind the peer. The pair's first
request emitted while its peer was still prefilling in both cases. All four
prompts were cold: zero cached tokens. The separate cache phase reused a
2,470-token RAM prefix in two concurrent requests, with 10 and 9 new prompt
tokens respectively and no substitution of disk restores.

Logs show 1,280-row and 512-row bulk profiles selected according to admission
room. The completed-prompt handoff ran with `ready_prompt_tail=1` even before
there was a decoder. Process swap remained zero during the observed test.

The server binary hash matched the running executable after qualification:
`ac8a88af6a7f99a03a85fd86bdec90f2ac2f540da326e80f063efb2ff3610b3c`.
Native runtime source revision: `2359733a`; final changes after that revision
are this report and receipts. All 125 CPU checks, focused SSE/HTTP lifecycle
checks, and the installed Pi parser fixture passed.

Bulk prefill still uses one stager at a time, so the second cold prompt includes
queueing. Mixed prefill/decode reduced the first request's decode rate to about
9.5 tokens/s; its peer decoded at about 16 tokens/s after prefill finished.
Graph-retirement/rebuild overhead and broader parallel-prefill throughput remain
performance work. This qualification checks transport, progress, cache reuse,
and measured throughput; it does not grade generated code or prove arbitrary
request mixes cannot encounter another defect.

Local raw observations and test receipts are under
`state/qualification/pi-agent-stall-20261112/` (ignored by Git).
