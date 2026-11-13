# Pi monitoring: output-limit responses reported as successful

During the November 13 live Pi session, request `resp_0000000000000065`
finished with 7,680 generated tokens and `finish=length`. The client had
requested a maximum of 16,384 tokens; the server can impose a smaller effective
generation budget. The Responses serializer nevertheless always emitted
`response.completed` with `status: completed`, including for a response whose
tool-call XML was cut off. The non-streaming serializer had the same defect.

This prevents clients from distinguishing a truncated generation from normal
completion. The observed request completed its executor work rather than
hanging; its end condition was misrepresented on the API. The identified Pi
process was stopped with SIGTERM after capturing the evidence, as requested.

## Fix

A shared completion-status rule identifies truncation from the effective
budget, preserving EOS and explicit stop sequences at the boundary. Responses
now emits `response.incomplete`, `status: incomplete`, and
`incomplete_details.reason: max_output_tokens`. Non-streaming JSON uses the
same classification. Partial assistant messages have status `incomplete`;
generated output and usage accounting are retained. A complete tool-call shape
cannot hide an exhausted output cap.

The bounded prefill test harness now accepts this valid output-budget terminal
while rejecting unexpected incomplete reasons and server failures. It retains
the actual terminal status rather than labeling every terminal a completion.

## Regression coverage

- A model-free SSE test reproduced the old failure before the production fix.
- The SSE tests cover text and thinking truncation, EOS exactly at the cap,
  terminal uniqueness, and a long tool body cut off at the observed 7,680-token
  effective cap. The long body is synthetic, so the test needs no model load.
- The actual HTTP lifecycle test checks streaming and non-streaming Responses,
  with a token cap, early completion, EOS, and explicit stop sequences.
- The CPU completion-status test checks the observed counts and 1,000 seeded
  boundary cases for ordinary replies and tool calls.
- The installed Pi parser consumes a generated capped stream and must report
  `stopReason: length` and `rawStopReason: incomplete.max_output_tokens`.

A small native check is available against an idle server:

```sh
python3 tools/qualify_responses_status.py --output state/qualification/NEW_NAME.json
node tests/integration/check_pi_responses_status.mjs \
  state/qualification/NEW_NAME.sse /path/to/pi-ai/dist/api/openai-responses-shared.js
```

The deployed native check **passed** for streaming and non-streaming requests.
Both returned four generated tokens with `status: incomplete` and reason
`max_output_tokens`. The captured native SSE stream was then consumed by the
installed Pi parser, which reported `length` with usage preserved. The server
is ready for another user session; the original Pi process remains stopped.

All **126 CPU checks** passed. The focused SSE, actual HTTP lifecycle and
completion-status fixtures passed, including the synthetic long tool body.
The native runtime source revision is `4fd23d1a`; subsequent changes only
record these results. This fix does not require re-running a long model
benchmark: generation numerics are unchanged and native verification needs
only a few generated tokens.

Local receipts, including the failing pre-fix assertion and monitoring logs, are in
`state/qualification/pi-response-truncation-20261113/` and
`state/qualification/pi-live-monitor-20261113/`.

## Other observations

Prefix reuse and unswapped baseline expert residency continued through prompts
above 100k tokens. Long prefills still queue behind the single bulk stager, and
tool arguments are buffered until the call is parsed. Those latency limitations
were observed during monitoring; this patch corrects terminal status and does
not implement incremental tool-argument streaming or preemptible bulk staging.
