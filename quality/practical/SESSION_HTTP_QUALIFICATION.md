# Manual sequential session/KV continuation check

This checks retained conversational state and suffix reuse. **It does not test
fair concurrent GPU generations.** The qualified adaptive manual profile has one
execution owner: SSE sends the current job's tokens, but another queued request
waits until that generation finishes. Generic paged sequence scheduling exists;
its adaptive registry integration is separately unqualified until the serving
engine's fail-fast/integration work is complete. Do not call2/4 open connections
2/4 active decode streams.

The checker defaults to a plan with no network calls:

```sh
python3 quality/practical/check_sessions_http.py --sessions 2
```

For an explicitly running qualified serial server (after official reference
exports release the GPU), start with context512, no MTP, four checkpoint slots
and32MiB copied-payload quota if testing two retained sessions:

```sh
# Set these on the existing manual server launch, not the client:
export LUCE_DS41_LIVE_SESSION_CACHE=1
export LUCE_DS41_SESSION_SNAPSHOT_MIB=32
# --max-ctx512 --prefix-cache-slots4 --prefix-cache-max-mib32
# --disk-prefix-cache off --prefill-cache-slots0
```

The actual flags take spaces, e.g. `--max-ctx 512`. Root's wrapper may expose
`DS41_PREFIX_CACHE_SLOTS`; that maps to the server's existing CLI flag.
Two checkpoint slots are sufficient for immediate continuation qualification,
but can legitimately evict another session because HTTP retains an inline ancestor
and the generated-turn checkpoint. Use `--expect-interleaved-cache` only when
that retention is explicitly configured. Initial32MiB/2slots remains useful:
its interleaved retention dimension can be inconclusive rather than a false bug.

```sh
python3 quality/practical/check_sessions_http.py --run-http \
  --base-url http://127.0.0.1:8080 --model YOUR_ACTUAL_SERVER_MODEL_NAME \
  --sessions 2 --expect-interleaved-cache --cancel-probe --idle-seconds 10 \
  --identity /path/to/run-identity.json \
  --output records/session-http-512-two-sessions.json
```

Identity is caller-declared JSON. Include the binary/source/weight/roster
identities, configured context, snapshot quota, logical checkpoint slots, MTP and
KV layout. The report also captures `/props`, full `/metrics` snapshots, per-case
requests/hashes, raw responses, usage, semantic checks and cache counters. It
updates atomically after each case and refuses an existing output path.

Each synthetic conversation has a distinct code. Requests ask for that code as
JSON, replay the actually observed assistant text, and then revisit conversations
in round-robin order. A wrong code fails the semantic task. Formatting-equivalent
JSON passes. No generated-token equality with a different precision/reference run
is required. Cached-prefix and new-suffix reuse is evidenced by
`0 < usage.prompt_tokens_details.cached_tokens < usage.prompt_tokens`; missing
counters or capacity-limited optional retention are explicitly unscored.

An optional quiet window allows ready expert updates to publish; before/after
publication counters are recorded, including each session's previous-use counter.
A cached-prefix/new-suffix request must span an observed publication to qualify
that per-session dimension. An update elsewhere in the run alone is insufficient.
If no such reuse occurs, that dimension remains
unscored, not assumed qualified. Counter resets likewise invalidate that claim.
The checker does not force a candidate, bypass the quality gate or change expert
weights. Suffix tokens use current expert versions while historical KV remains
in its fixed representation; no per-expert KV conversion is expected.

The cancellation probe runs **after** A/B retention checks, so a third request
cannot accidentally evict their checkpoints and cause a false failure. It closes
an SSE connection after its first content delta, then makes a fresh independent
semantic request. Record server-side cancellation logs too: a client close alone
is not proof that a generation was cancelled rather than completed. It does not
induce host pressure or test severe reclamation; that remains a separate gate.

Requests use32 output tokens; the cancellation probe caps96. Request socket
timeouts are at most60seconds and the transport stops issuing work after its
600second overall deadline. This is not a throughput benchmark. Decode throughput,
TTFT fairness and fairness under long prefill need a separate simultaneous-SSE
measurement and the forthcoming per-request scheduler.

## Capacity and qualification scope

Native source/CPU evidence is in `adaptive/SESSION_CONTINUATION_QUALIFICATION.md`
in the Lucebox repository. At512context, one copied state is7,507,968 locked bytes
without MTP, or15,372,288 bytes with3MTP target-feature layers. Thus four copied
slots need29MiB or59MiB respectively;32MiB is not enough for four MTP checkpoints.
A1/2/4-session conservative plan can require2/4/8 checkpoint slots, not1/2/4.
Larger quotas require separate complete startup admission; no reduction to the
host reserve or inference promise is implied.

Cold requests and restoring another saved session must materialize the previous
live alias before overwriting its KV. Immediate continuation consumes its alias
without copying. Failure to admit an optional pinned copy permits cold fallback;
there must be no pageable F16 snapshot fallback. Existing persistent snapshots
remain charged/pinned under moderate pressure while new bookings pause. Severe
coverage pressure must refuse/cancel inference until safe recovery. Target park
or shutdown destroys snapshots; draft-only lifecycle feature/alias handling needs
its own qualification and is excluded from the initial no-MTP run.

CPU mock checks, with no network/model/GPU:

```sh
python3 quality/practical/test_sessions_http.py
```

These validate scenario construction, semantic isolation failures, cache-counter
interpretation, explicit capacity-inconclusive handling, observed update counters,
and cancellation/recovery ordering. Actual model HTTP execution remains pending.

## Stronger generated-answer reuse gate

Use `--expect-generated-turn-cache` with the explicit `--agent-turn-cache` server option and the current ordinary-chat implementation. A continuation must report agent_turn_cache_hit=true and cached_tokens greater than that session’s preceding prompt length. This distinguishes reuse of decoded answer state from a valid but much shallower system/ancestor prefix. Semantic and ordinary prefix counters are still scored separately. The original0263827 run predates this gate and must not be reinterpreted as passing it.
