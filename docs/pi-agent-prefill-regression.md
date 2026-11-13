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

The native server builds. All 124 CPU checks in `scripts/check.sh` pass, as do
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

The fixes are built but **have not been deployed or GPU-qualified**: two real
requests were still active during this investigation. The service was left
running to preserve them. The existing process continues to use the old code.
After that session finishes, restart manually:

```sh
systemctl --user restart ds41-server
```

Then repeat two concurrent realistic coding prompts and verify that the first
completed bulk prefix reaches decode before its peer finishes, inspect actual
row classes and inter-token gaps, and measure prefill throughput. No post-fix
speedup is claimed until that run. Graph-retirement/rebuild overhead during
mixed prefill/decode remains a separate profiling concern.

Local raw observations and test receipts are under
`state/qualification/pi-agent-stall-20261112/` (ignored by Git).
